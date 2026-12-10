#
# seq2seq_ops.py
# Graph-mode (tf.compat.v1) replacements for the tf.contrib.rnn / tf.contrib.seq2seq
# APIs used by the original TensorFlow 1.13 implementation, which no longer exist in
# TensorFlow 2.x with Keras 3.
#
# All sequences have a fixed maximum length (the model's max_sequence_length), so the
# recurrences are unrolled statically in Python instead of using tf.while_loop.
#

import collections
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()

LSTMState = collections.namedtuple('LSTMState', ('c', 'h'))

BeamSearchDecoderOutput = collections.namedtuple(
    'BeamSearchDecoderOutput', ('scores', 'predicted_ids', 'parent_ids'))


def dense(x, units, scope, use_bias=True):
    """Fully connected layer. Works on rank-2 or rank-3 inputs."""
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        in_dim = x.get_shape().as_list()[-1]
        kernel = tf.get_variable('kernel', shape=[in_dim, units])
        y = tf.tensordot(x, kernel, [[x.get_shape().ndims - 1], [0]])
        if use_bias:
            bias = tf.get_variable('bias', shape=[units], initializer=tf.zeros_initializer())
            y = y + bias
        return y


def lstm_step(x, state, num_units, scope, forget_bias=1.0):
    """One step of a basic LSTM cell (same gate layout as tf.contrib.rnn.BasicLSTMCell)."""
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        in_dim = x.get_shape().as_list()[-1]
        kernel = tf.get_variable('kernel', shape=[in_dim + num_units, 4 * num_units])
        bias = tf.get_variable('bias', shape=[4 * num_units], initializer=tf.zeros_initializer())
        gates = tf.matmul(tf.concat([x, state.h], 1), kernel) + bias
        i, j, f, o = tf.split(gates, 4, axis=1)
        c = state.c * tf.sigmoid(f + forget_bias) + tf.sigmoid(i) * tf.tanh(j)
        h = tf.tanh(c) * tf.sigmoid(o)
        return h, LSTMState(c=c, h=h)


def stacked_lstm_step(x, states, num_units, keep_prob, scope):
    """One step of a multi-layer LSTM with input dropout on every layer.

    :param keep_prob: input keep probability, or None to disable dropout (inference).
    """
    new_states = []
    for layer, state in enumerate(states):
        if keep_prob is not None:
            x = tf.nn.dropout(x, rate=1.0 - keep_prob)
        x, new_state = lstm_step(x, state, num_units, '{0}/layer_{1}'.format(scope, layer))
        new_states.append(new_state)
    return x, tuple(new_states)


def zero_states(batch_size, num_units, num_layers):
    return tuple(LSTMState(c=tf.zeros([batch_size, num_units]), h=tf.zeros([batch_size, num_units]))
                 for _ in range(num_layers))


def _masked_rnn(inputs, sequence_length, num_units, num_layers, keep_prob, scope):
    """Runs a stacked LSTM over [batch, time, dim] inputs, honouring sequence_length the way
    tf.nn.dynamic_rnn does: outputs past the end are zero and the state is carried through."""
    batch_size, max_time = inputs.get_shape().as_list()[:2]
    states = zero_states(batch_size, num_units, num_layers)
    outputs = []
    for t in range(max_time):
        out, new_states = stacked_lstm_step(inputs[:, t], states, num_units, keep_prob, scope)
        valid = tf.expand_dims(t < sequence_length, 1)
        outputs.append(tf.where_v2(valid, out, tf.zeros_like(out)))
        states = tuple(LSTMState(c=tf.where_v2(valid, n.c, o.c), h=tf.where_v2(valid, n.h, o.h))
                       for n, o in zip(new_states, states))
    return tf.stack(outputs, axis=1), states


def bidirectional_encoder(inputs, sequence_length, num_units, num_layers, keep_prob, scope='encoder'):
    """Bidirectional multi-layer LSTM encoder.

    :return:
        ((fw_outputs, bw_outputs), (fw_states, bw_states)), matching the structure returned by
        tf.nn.bidirectional_dynamic_rnn with MultiRNNCell cells.
    """
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        fw_out, fw_state = _masked_rnn(inputs, sequence_length, num_units, num_layers, keep_prob, 'fw')
        rev_inputs = tf.reverse_sequence(inputs, sequence_length, seq_axis=1, batch_axis=0)
        bw_out, bw_state = _masked_rnn(rev_inputs, sequence_length, num_units, num_layers, keep_prob, 'bw')
        bw_out = tf.reverse_sequence(bw_out, sequence_length, seq_axis=1, batch_axis=0)
    return (fw_out, bw_out), (fw_state, bw_state)


def decode_train(dec_embed_input, initial_state, num_units, keep_prob, vocab_size, scope):
    """Teacher-forced decoding. Returns logits [batch, time, vocab]."""
    max_time = dec_embed_input.get_shape().as_list()[1]
    states = initial_state
    outputs = []
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        for t in range(max_time):
            out, states = stacked_lstm_step(dec_embed_input[:, t], states, num_units, keep_prob, 'cell')
            outputs.append(out)
        return dense(tf.stack(outputs, axis=1), vocab_size, 'projection')


def decode_greedy(embeddings, start_tokens, end_token, initial_state, num_units, vocab_size, max_time, scope):
    """Greedy decoding. Once a sequence has emitted end_token, later logits are zero
    (as with dynamic_decode(impute_finished=True)). Returns logits [batch, time, vocab]."""
    states = initial_state
    ids = start_tokens
    finished = tf.zeros_like(start_tokens, dtype=tf.bool)
    outputs = []
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        for _ in range(max_time):
            out, new_states = stacked_lstm_step(
                tf.nn.embedding_lookup(embeddings, ids), states, num_units, None, 'cell')
            logits = dense(out, vocab_size, 'projection')
            done = tf.expand_dims(finished, 1)
            outputs.append(tf.where_v2(done, tf.zeros_like(logits), logits))
            states = tuple(LSTMState(c=tf.where_v2(done, o.c, n.c), h=tf.where_v2(done, o.h, n.h))
                           for n, o in zip(new_states, states))
            ids = tf.argmax(logits, axis=-1, output_type=tf.int32)
            finished = tf.logical_or(finished, tf.equal(ids, end_token))
        return tf.stack(outputs, axis=1)


def _gather_beams(x, beam_ids, batch_size, beam_width):
    """Reorders a [batch*beam, ...] tensor by per-batch beam indices [batch, beam]."""
    shape = x.get_shape().as_list()
    x = tf.reshape(x, [batch_size, beam_width] + shape[1:])
    x = tf.gather(x, beam_ids, batch_dims=1)
    return tf.reshape(x, [batch_size * beam_width] + shape[1:])


def decode_beam(embeddings, start_tokens, end_token, initial_state, num_units, vocab_size, max_time,
                beam_width, scope):
    """Beam search decoding (length penalty 0), replacing tf.contrib.seq2seq.BeamSearchDecoder.

    :param initial_state: per-layer LSTMState tensors of shape [batch, units] (not tiled).
    :return:
        BeamSearchDecoderOutput with scores, predicted_ids and parent_ids of shape
        [batch, time, beam], as in the contrib decoder's beam_search_decoder_output.
    """
    batch_size = start_tokens.get_shape().as_list()[0]
    states = tuple(LSTMState(c=tf.repeat(s.c, beam_width, axis=0), h=tf.repeat(s.h, beam_width, axis=0))
                   for s in initial_state)
    ids = tf.repeat(start_tokens, beam_width, axis=0)

    # Only the first beam is live at the start.
    log_probs = tf.tile(tf.constant([[0.] + [-float('inf')] * (beam_width - 1)]), [batch_size, 1])
    finished = tf.zeros([batch_size, beam_width], dtype=tf.bool)

    eos_only = tf.where_v2(tf.equal(tf.range(vocab_size), end_token), 0., -float('inf'))

    all_scores, all_ids, all_parents = [], [], []
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        for t in range(max_time):
            out, states = stacked_lstm_step(
                tf.nn.embedding_lookup(embeddings, ids), states, num_units, None, 'cell')
            step_log_probs = tf.nn.log_softmax(dense(out, vocab_size, 'projection'))
            step_log_probs = tf.reshape(step_log_probs, [batch_size, beam_width, vocab_size])

            # A finished beam can only extend itself with end_token at no cost.
            step_log_probs = tf.where_v2(tf.expand_dims(finished, 2), eos_only, step_log_probs)
            total = tf.expand_dims(log_probs, 2) + step_log_probs

            flat = total[:, 0] if t == 0 else tf.reshape(total, [batch_size, -1])
            scores, indices = tf.nn.top_k(flat, k=beam_width)
            word_ids = indices % vocab_size
            beam_ids = indices // vocab_size

            finished = tf.logical_or(tf.gather(finished, beam_ids, batch_dims=1), tf.equal(word_ids, end_token))
            states = tuple(LSTMState(c=_gather_beams(s.c, beam_ids, batch_size, beam_width),
                                     h=_gather_beams(s.h, beam_ids, batch_size, beam_width)) for s in states)
            log_probs = scores
            ids = tf.reshape(word_ids, [-1])

            all_scores.append(scores)
            all_ids.append(word_ids)
            all_parents.append(beam_ids)

    return BeamSearchDecoderOutput(scores=tf.stack(all_scores, axis=1),
                                   predicted_ids=tf.stack(all_ids, axis=1),
                                   parent_ids=tf.stack(all_parents, axis=1))


def sequence_loss(logits, targets, weights):
    """Weighted cross entropy averaged over timesteps and batch (tf.contrib.seq2seq.sequence_loss)."""
    crossent = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=targets, logits=logits)
    return tf.div_no_nan(tf.reduce_sum(crossent * weights), tf.reduce_sum(weights))
