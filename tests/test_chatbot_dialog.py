"""Unit tests for the ChatBot Dialog module (10 - RNN/ChatBot/dialog.py)."""
import sys
import os
import tempfile
import unittest
from unittest.mock import MagicMock

# Mock tensorflow before importing dialog module (must persist for the process)
tf_mock = MagicMock()
tf_mock.app.flags.DEFINE_string = MagicMock()
tf_mock.app.flags.DEFINE_boolean = MagicMock()
tf_mock.app.flags.DEFINE_integer = MagicMock()
tf_mock.app.flags.FLAGS = MagicMock()
tf_mock.app.flags.FLAGS.data_loop = False

sys.modules.setdefault('tensorflow', tf_mock)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '10 - RNN', 'ChatBot'))
from dialog import Dialog


class TestDialogInit(unittest.TestCase):
    """Test Dialog initialization."""

    def setUp(self):
        self.dialog = Dialog()

    def test_initial_state(self):
        self.assertEqual(self.dialog.vocab_list, [])
        self.assertEqual(self.dialog.vocab_dict, {})
        self.assertEqual(self.dialog.vocab_size, 0)
        self.assertEqual(self.dialog.examples, [])
        self.assertEqual(self.dialog._index_in_epoch, 0)

    def test_special_token_ids(self):
        self.assertEqual(Dialog._PAD_ID_, 0)
        self.assertEqual(Dialog._STA_ID_, 1)
        self.assertEqual(Dialog._EOS_ID_, 2)
        self.assertEqual(Dialog._UNK_ID_, 3)

    def test_special_tokens(self):
        self.assertEqual(Dialog._PAD_, "_PAD_")
        self.assertEqual(Dialog._STA_, "_STA_")
        self.assertEqual(Dialog._EOS_, "_EOS_")
        self.assertEqual(Dialog._UNK_, "_UNK_")


class TestDialogTokenizer(unittest.TestCase):
    """Test Dialog.tokenizer() method."""

    def setUp(self):
        self.dialog = Dialog()

    def test_simple_sentence(self):
        tokens = self.dialog.tokenizer("hello world")
        self.assertEqual(tokens, ["hello", "world"])

    def test_punctuation_split(self):
        tokens = self.dialog.tokenizer("hello, world!")
        self.assertIn("hello", tokens)
        self.assertIn(",", tokens)
        self.assertIn("world", tokens)
        self.assertIn("!", tokens)

    def test_empty_string(self):
        tokens = self.dialog.tokenizer("")
        self.assertEqual(tokens, [])

    def test_multiple_spaces(self):
        tokens = self.dialog.tokenizer("hello   world")
        self.assertEqual(tokens, ["hello", "world"])

    def test_quotes_and_special(self):
        tokens = self.dialog.tokenizer('he said "hello"')
        self.assertIn('"', tokens)
        self.assertIn("hello", tokens)

    def test_parentheses(self):
        tokens = self.dialog.tokenizer("test (value)")
        self.assertIn("(", tokens)
        self.assertIn("value", tokens)
        self.assertIn(")", tokens)


class TestDialogPad(unittest.TestCase):
    """Test Dialog.pad() and Dialog.pad_left() methods."""

    def setUp(self):
        self.dialog = Dialog()

    def test_pad_shorter_sequence(self):
        result = self.dialog.pad([1, 2, 3], 5)
        self.assertEqual(result, [1, 2, 3, 0, 0])

    def test_pad_exact_length(self):
        result = self.dialog.pad([1, 2, 3], 3)
        self.assertEqual(result, [1, 2, 3])

    def test_pad_longer_sequence(self):
        result = self.dialog.pad([1, 2, 3, 4, 5], 3)
        self.assertEqual(result, [1, 2, 3, 4, 5])

    def test_pad_with_start_token(self):
        result = self.dialog.pad([1, 2, 3], 5, start=True)
        self.assertEqual(result, [Dialog._STA_ID_, 1, 2, 3, 0])

    def test_pad_with_eos_token(self):
        result = self.dialog.pad([1, 2, 3], 5, eos=True)
        self.assertEqual(result, [1, 2, 3, Dialog._EOS_ID_, 0])

    def test_pad_left_shorter_sequence(self):
        result = self.dialog.pad_left([1, 2, 3], 5)
        self.assertEqual(result, [0, 0, 1, 2, 3])

    def test_pad_left_exact_length(self):
        result = self.dialog.pad_left([1, 2, 3], 3)
        self.assertEqual(result, [1, 2, 3])

    def test_pad_left_longer_sequence(self):
        result = self.dialog.pad_left([1, 2, 3, 4, 5], 3)
        self.assertEqual(result, [1, 2, 3, 4, 5])


class TestDialogTokenConversion(unittest.TestCase):
    """Test token-to-id and id-to-token conversions."""

    def setUp(self):
        self.dialog = Dialog()
        self.dialog.vocab_list = ["_PAD_", "_STA_", "_EOS_", "_UNK_", "hello", "world"]
        self.dialog.vocab_dict = {"_PAD_": 0, "_STA_": 1, "_EOS_": 2, "_UNK_": 3,
                                   "hello": 4, "world": 5}
        self.dialog.vocab_size = 6

    def test_tokens_to_ids(self):
        ids = self.dialog.tokens_to_ids(["hello", "world"])
        self.assertEqual(ids, [4, 5])

    def test_tokens_to_ids_unknown(self):
        ids = self.dialog.tokens_to_ids(["hello", "unknown_word"])
        self.assertEqual(ids, [4, Dialog._UNK_ID_])

    def test_ids_to_tokens(self):
        tokens = self.dialog.ids_to_tokens([4, 5])
        self.assertEqual(tokens, ["hello", "world"])

    def test_roundtrip(self):
        original_tokens = ["hello", "world"]
        ids = self.dialog.tokens_to_ids(original_tokens)
        recovered = self.dialog.ids_to_tokens(ids)
        self.assertEqual(original_tokens, recovered)


class TestDialogHelpers(unittest.TestCase):
    """Test helper methods: is_eos, is_defined, cut_eos, decode_to_string."""

    def setUp(self):
        self.dialog = Dialog()
        self.dialog.vocab_list = ["_PAD_", "_STA_", "_EOS_", "_UNK_", "hello", "world"]
        self.dialog.vocab_dict = {"_PAD_": 0, "_STA_": 1, "_EOS_": 2, "_UNK_": 3,
                                   "hello": 4, "world": 5}
        self.dialog.vocab_size = 6

    def test_is_eos_true(self):
        self.assertTrue(self.dialog.is_eos(Dialog._EOS_ID_))

    def test_is_eos_false(self):
        self.assertFalse(self.dialog.is_eos(4))

    def test_is_defined_for_special_tokens(self):
        self.assertTrue(self.dialog.is_defined(Dialog._PAD_ID_))
        self.assertTrue(self.dialog.is_defined(Dialog._STA_ID_))
        self.assertTrue(self.dialog.is_defined(Dialog._EOS_ID_))
        self.assertTrue(self.dialog.is_defined(Dialog._UNK_ID_))

    def test_is_defined_false_for_regular(self):
        self.assertFalse(self.dialog.is_defined(4))
        self.assertFalse(self.dialog.is_defined(5))

    def test_cut_eos(self):
        indices = [4, 5, Dialog._EOS_ID_, 0, 0]
        result = self.dialog.cut_eos(indices)
        self.assertEqual(result, [4, 5])

    def test_decode_to_string(self):
        tokens = ["hello", "world"]
        result = self.dialog.decode_to_string(tokens)
        self.assertEqual(result, "hello world")

    def test_decode_to_string_strips(self):
        tokens = [" hello", "world "]
        result = self.dialog.decode_to_string(tokens)
        # ' '.join([" hello", "world "]) = " hello world " -> strip() = "hello world"
        self.assertEqual(result, "hello world")

    def test_decode_with_indices(self):
        indices = [[4, 5]]
        result = self.dialog.decode(indices)
        self.assertEqual(result, [["hello", "world"]])

    def test_decode_as_string(self):
        indices = [[4, 5]]
        result = self.dialog.decode(indices, string=True)
        self.assertEqual(result, "hello world")


class TestDialogMaxLen(unittest.TestCase):
    """Test Dialog.max_len() method."""

    def setUp(self):
        self.dialog = Dialog()

    def test_max_len_simple(self):
        batch = [[1, 2, 3], [4, 5], [1, 2], [3, 4, 5, 6]]
        max_in, max_out = self.dialog.max_len(batch)
        self.assertEqual(max_in, 3)
        self.assertEqual(max_out, 5)  # max output + 1

    def test_max_len_equal_lengths(self):
        batch = [[1, 2], [3, 4], [5, 6], [7, 8]]
        max_in, max_out = self.dialog.max_len(batch)
        self.assertEqual(max_in, 2)
        self.assertEqual(max_out, 3)  # 2 + 1


class TestDialogTransform(unittest.TestCase):
    """Test Dialog.transform() method."""

    def setUp(self):
        self.dialog = Dialog()
        self.dialog.vocab_list = ["_PAD_", "_STA_", "_EOS_", "_UNK_", "a", "b", "c"]
        self.dialog.vocab_dict = {"_PAD_": 0, "_STA_": 1, "_EOS_": 2, "_UNK_": 3,
                                   "a": 4, "b": 5, "c": 6}
        self.dialog.vocab_size = 7

    def test_transform_shapes(self):
        enc_input, dec_input, target = self.dialog.transform([4, 5], [5, 6], 3, 4)
        # enc_input: padded to input_max, one-hot encoded, reversed
        self.assertEqual(enc_input.shape, (3, 7))
        # dec_input: padded with start to output_max, one-hot encoded
        self.assertEqual(dec_input.shape, (4, 7))
        # target: padded with eos to output_max (list of ids)
        self.assertEqual(len(target), 4)

    def test_transform_enc_reversed(self):
        enc_input, _, _ = self.dialog.transform([4, 5], [5, 6], 3, 4)
        # Input [4, 5] padded to [4, 5, 0] then reversed to [0, 5, 4]
        # One-hot: row 0 should be _PAD_ (index 0), row 1 should be 'b' (index 5)
        self.assertEqual(enc_input[0][0], 1)  # PAD
        self.assertEqual(enc_input[1][5], 1)  # 'b'
        self.assertEqual(enc_input[2][4], 1)  # 'a'

    def test_transform_dec_starts_with_sta(self):
        _, dec_input, _ = self.dialog.transform([4, 5], [5, 6], 3, 4)
        # dec_input: [_STA_, 5, 6] padded to length 4 → [_STA_, 5, 6, 0]
        self.assertEqual(dec_input[0][Dialog._STA_ID_], 1)

    def test_transform_target_ends_with_eos(self):
        _, _, target = self.dialog.transform([4, 5], [5, 6], 3, 4)
        # target: [5, 6, _EOS_] padded to length 4 → [5, 6, _EOS_, 0]
        self.assertEqual(target[0], 5)
        self.assertEqual(target[1], 6)
        self.assertEqual(target[2], Dialog._EOS_ID_)


class TestDialogLoadExamples(unittest.TestCase):
    """Test Dialog.load_examples() with a temp file."""

    def setUp(self):
        self.dialog = Dialog()
        self.dialog.vocab_list = ["_PAD_", "_STA_", "_EOS_", "_UNK_", "hello", "world"]
        self.dialog.vocab_dict = {"_PAD_": 0, "_STA_": 1, "_EOS_": 2, "_UNK_": 3,
                                   "hello": 4, "world": 5}
        self.dialog.vocab_size = 6

    def test_load_examples(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False,
                                         encoding='utf-8') as f:
            f.write("hello world\n")
            f.write("world hello\n")
            tmp_path = f.name

        try:
            self.dialog.load_examples(tmp_path)
            self.assertEqual(len(self.dialog.examples), 2)
            self.assertEqual(self.dialog.examples[0], [4, 5])
            self.assertEqual(self.dialog.examples[1], [5, 4])
        finally:
            os.unlink(tmp_path)


class TestDialogBuildVocab(unittest.TestCase):
    """Test Dialog.build_vocab() with temp files."""

    def setUp(self):
        self.dialog = Dialog()

    def test_build_and_load_vocab(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False,
                                         encoding='utf-8') as data_f:
            data_f.write("hello world\nhello again\n")
            data_path = data_f.name

        vocab_path = data_path + '.voc'

        try:
            self.dialog.build_vocab(data_path, vocab_path)
            # build_vocab only writes the file; load_vocab populates internal state
            self.dialog.load_vocab(vocab_path)
            # Should have special tokens + unique words
            self.assertGreater(self.dialog.vocab_size, 4)
            self.assertIn("hello", self.dialog.vocab_dict)
            self.assertIn("world", self.dialog.vocab_dict)
            self.assertIn("again", self.dialog.vocab_dict)
            # Special tokens should be first (as IDs, stored in _PRE_DEFINED_)
            self.assertEqual(self.dialog.vocab_list[0], Dialog._PAD_ID_)
            self.assertEqual(self.dialog.vocab_list[1], Dialog._STA_ID_)
            self.assertEqual(self.dialog.vocab_list[2], Dialog._EOS_ID_)
            self.assertEqual(self.dialog.vocab_list[3], Dialog._UNK_ID_)
        finally:
            os.unlink(data_path)
            if os.path.exists(vocab_path):
                os.unlink(vocab_path)


if __name__ == '__main__':
    unittest.main()
