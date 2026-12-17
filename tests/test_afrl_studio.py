"""Automated regression and round-trip unit tests for AFRL Studio v1.7.

Run with:
    python -m unittest discover -s tests -v
"""

import ast
import csv
import glob
import importlib
import multiprocessing as mp
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _sub in (
    "",
    "fragment_extractor",
    "feature_extractor",
    os.path.join("feature_extractor", "NIST"),
    os.path.join("feature_extractor", "HEDGE_specials"),
    os.path.join("feature_extractor", "BFLCp_specials"),
    os.path.join("feature_extractor", "SOTA_specials"),
    os.path.join("feature_extractor", "AFRL_specials"),
    os.path.join("feature_extractor", "EnCoD_specials"),
    os.path.join("feature_extractor", "Triumvir_specials"),
    "combine_csv",
):
    p = os.path.join(REPO_ROOT, _sub) if _sub else REPO_ROOT
    if p not in sys.path:
        sys.path.insert(0, p)

from AFRL_fspecials import AFRL_test, local_nibble_variance
from HEDGE_fspecials import HEDGE_test, chi2_uniform, chi_test_absolute, chi_test_confidence
from BFLCp_fspecials import (
    byte_frequency_distribution,
    discrete_fourier_transform,
    lempel_ziv_complexity,
    monte_carlo_pi_approximation,
)
from SOTA_fspecials import (
    byte_statistical_moments,
    ks_uniformity_test,
    wasserstein_uniform_distance,
    index_of_coincidence,
    generalized_entropies,
    serial_and_lag_autocorrelation,
    markov_bigram_features,
    byte_difference_features,
    recompression_ratios,
    haar_wavelet_detail_ratio,
    spectral_flatness_measure,
    structural_run_and_ascii,
)
from nist_suite import (
    monobit_test,
    frequency_within_block_test,
    runs_test,
    longest_run_ones_in_a_block_test,
    binary_matrix_rank_test,
    dft_test,
    non_overlapping_template_matching_test,
    overlapping_template_matching_test,
    maurers_universal_test,
    linear_complexity_test,
    serial_test,
    approximate_entropy_test,
    cumulative_sums_test,
    random_excursion_test,
    random_excursion_variant_test,
)
from EnCoD_fspecials import (
    train_encod_model,
    load_encod_model,
    inspect_encod_model_summary,
    predict_encod_batch,
)
from BFLCp_dnn import (
    train_bflcp_model,
    load_bflcp_model,
    inspect_bflcp_model_summary,
    predict_bflcp_batch,
)
from Triumvir_ensemble import (
    train_triumvir_model,
    load_triumvir_model,
    inspect_triumvir_model_summary,
    predict_triumvir_batch,
)
from nn_utils import (
    BatchNorm1dLayer,
    LinearLayer,
    SequentialMLP,
    detect_header_and_frag_width,
    iter_uint8_csv_chunks,
)
from extract_whole_folder_fragments import extract_whole_folder_fragments
from extract_each_file_fragments import extract_random_fragments_file, extract_random_fragments_file_random_pad
from combine import concatenate_rows_gui, concatenate_columns_gui


class _DummyElement:
    def update(self, *args, **kwargs):
        return None


class _DummyWindow:
    """Headless mock for FreeSimpleGUI Window during Stage 1 & Stage 4 tests."""

    def __init__(self):
        self._el = _DummyElement()

    def __getitem__(self, key):
        return self._el

    def read(self, timeout=0):
        return ("__TIMEOUT__", {})

    def refresh(self):
        return None


def _write_uint8_csv(path: str, arr: np.ndarray) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in arr:
            writer.writerow(row.tolist())


class TestStage1FragmentExtraction(unittest.TestCase):
    def test_whole_folder_and_per_file_slicing(self):
        rng = np.random.default_rng(12345)
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = os.path.join(tmp, "raw")
            os.makedirs(src_dir, exist_ok=True)
            for idx in range(3):
                payload = rng.integers(0, 256, size=2048, dtype=np.uint8).tobytes()
                with open(os.path.join(src_dir, f"file_{idx}.bin"), "wb") as f:
                    f.write(payload)

            win = _DummyWindow()
            out_whole = os.path.join(tmp, "whole.csv")
            with patch("extract_whole_folder_fragments.psg.popup"), patch("extract_whole_folder_fragments.psg.popup_error"):
                ok = extract_whole_folder_fragments(win, src_dir, fragment_size=256, total_fragments=10, dest_csv=out_whole)
            self.assertTrue(ok)
            arr_whole = np.loadtxt(out_whole, delimiter=",", dtype=np.int64)
            self.assertEqual(arr_whole.shape, (10, 256))
            self.assertTrue(np.all((arr_whole >= 0) & (arr_whole <= 255)))

            out_per_file = os.path.join(tmp, "per_file.csv")
            with patch("extract_each_file_fragments.psg.popup"), patch("extract_each_file_fragments.psg.popup_error"):
                ok_pf = extract_random_fragments_file(win, src_dir, fragment_size=256, num_fragments=2, dest_csv=out_per_file)
            self.assertTrue(ok_pf)
            arr_pf = np.loadtxt(out_per_file, delimiter=",", dtype=np.int64)
            self.assertEqual(arr_pf.shape, (6, 256))
            self.assertTrue(np.all((arr_pf >= 0) & (arr_pf <= 255)))

    def test_exact_multiple_and_small_only_random_padding(self):
        with tempfile.TemporaryDirectory() as tmp:
            win = _DummyWindow()
            src_exact = os.path.join(tmp, "exact")
            os.makedirs(os.path.join(src_exact, "nested_subdir"), exist_ok=True)
            b_exact = bytes(range(256))
            with open(os.path.join(src_exact, "one_block.bin"), "wb") as f:
                f.write(b_exact)

            out_exact = os.path.join(tmp, "exact.csv")
            with patch("extract_each_file_fragments.psg.popup"), patch("extract_each_file_fragments.psg.popup_error"):
                ok_ex = extract_random_fragments_file(win, src_exact, fragment_size=256, num_fragments=1, dest_csv=out_exact)
            self.assertTrue(ok_ex)
            arr_ex = np.loadtxt(out_exact, delimiter=",", dtype=np.uint8).reshape(-1, 256)
            self.assertEqual(arr_ex.shape, (1, 256))
            self.assertTrue(np.array_equal(arr_ex[0], np.frombuffer(b_exact, dtype=np.uint8)))

            out_whole_subdir = os.path.join(tmp, "whole_subdir.csv")
            with patch("extract_whole_folder_fragments.psg.popup"), patch("extract_whole_folder_fragments.psg.popup_error"):
                ok_ws = extract_whole_folder_fragments(win, src_exact, fragment_size=256, total_fragments=1, dest_csv=out_whole_subdir)
            self.assertTrue(ok_ws)

            src_pad = os.path.join(tmp, "pad")
            os.makedirs(src_pad, exist_ok=True)
            # 257-byte file: only the first full 256-byte chunk is valid; the 1-byte tail must NOT be random-padded.
            large_bytes = np.arange(257, dtype=np.uint8) % 251
            with open(os.path.join(src_pad, "large_257.bin"), "wb") as f:
                f.write(large_bytes.tobytes())
            # 100-byte file (< L=256): padded to 256 bytes in random-pad mode.
            small_prefix = np.full(100, 77, dtype=np.uint8)
            with open(os.path.join(src_pad, "small_100.bin"), "wb") as f:
                f.write(small_prefix.tobytes())

            out_pad = os.path.join(tmp, "pad.csv")
            with patch("extract_each_file_fragments.psg.popup"), patch("extract_each_file_fragments.psg.popup_error"):
                ok_pad = extract_random_fragments_file_random_pad(win, src_pad, fragment_size=256, num_fragments=1, dest_csv=out_pad)
            self.assertTrue(ok_pad)
            arr_pad = np.loadtxt(out_pad, delimiter=",", dtype=np.uint8).reshape(-1, 256)
            self.assertEqual(arr_pad.shape, (2, 256))
            row_sigs = {tuple(r.tolist()) for r in arr_pad}
            self.assertIn(tuple(large_bytes[:256].tolist()), row_sigs)
            self.assertTrue(any(np.array_equal(r[:100], small_prefix) for r in arr_pad))


class TestStage2FeaturesAndSampleRegression(unittest.TestCase):
    def test_any_length_feature_extraction_no_nan(self):
        rng = np.random.default_rng(2026)
        for frag_len in (256, 512, 4096):
            enc = rng.integers(0, 256, size=frag_len, dtype=np.uint8)
            unenc = np.tile(np.arange(32, dtype=np.uint8), frag_len // 32)
            for vec in (enc, unenc):
                bits = np.unpackbits(vec)
                # Core NIST checks
                for fn in (
                    monobit_test,
                    frequency_within_block_test,
                    runs_test,
                    longest_run_ones_in_a_block_test,
                    binary_matrix_rank_test,
                    dft_test,
                    non_overlapping_template_matching_test,
                    overlapping_template_matching_test,
                    maurers_universal_test,
                    linear_complexity_test,
                    serial_test,
                    approximate_entropy_test,
                    cumulative_sums_test,
                    random_excursion_test,
                    random_excursion_variant_test,
                ):
                    res = fn(bits)
                    self.assertIsNotNone(res)
                    if res[1] is not None:
                        self.assertTrue(np.isfinite(res[1]), f"{fn.__name__} returned non-finite p-value {res[1]}")
                    if res[2] is not None:
                        self.assertTrue(np.all(np.isfinite(res[2])), f"{fn.__name__} returned non-finite list {res[2]}")

                # HEDGE, BFLCp, SOTA, AFRL
                c2 = chi2_uniform(vec, Length=frag_len)
                self.assertEqual(len(c2), 2)
                self.assertTrue(np.all(np.isfinite(c2)))
                self.assertIn(chi_test_absolute(c2[0], length=frag_len), (0, 1))
                self.assertIn(chi_test_confidence(c2[1]), (0, 1))

                bfd = byte_frequency_distribution(vec)
                self.assertEqual(bfd.shape, (256,))
                self.assertAlmostEqual(float(np.sum(bfd)), 1.0, places=5)

                dft = discrete_fourier_transform(vec)
                self.assertEqual(dft.shape, (10,))
                self.assertTrue(np.all(np.isfinite(dft)))

                lz = lempel_ziv_complexity(vec)
                self.assertTrue(np.isfinite(lz) and lz > 0.0)
                mc = monte_carlo_pi_approximation(vec)
                self.assertTrue(np.isfinite(mc))

                for vals in (
                    byte_statistical_moments(vec),
                    ks_uniformity_test(vec),
                    [wasserstein_uniform_distance(vec)],
                    [index_of_coincidence(vec)],
                    generalized_entropies(vec),
                    serial_and_lag_autocorrelation(vec),
                    markov_bigram_features(vec),
                    byte_difference_features(vec),
                    recompression_ratios(vec),
                    [haar_wavelet_detail_ratio(vec)],
                    [spectral_flatness_measure(vec)],
                    structural_run_and_ascii(vec),
                ):
                    self.assertTrue(np.all(np.isfinite(vals)))

                lnv_pass, lnv_stat, _ = local_nibble_variance(vec)
                self.assertTrue(np.isfinite(lnv_stat))
                self.assertIn(int(lnv_pass), (0, 1))

            # Structured repeating fragment must be flagged unencrypted (0)
            self.assertEqual(AFRL_test(unenc), 0)
            self.assertEqual(HEDGE_test(unenc), 0)

        # Balanced 256-byte table & periodic 12-bit motif: must never emit NaN or raise ValueError
        balanced_4k = np.tile(np.arange(256, dtype=np.uint8), 16)
        bal_bits = np.unpackbits(balanced_4k)
        aet_ok, aet_p, _ = approximate_entropy_test(bal_bits)
        self.assertTrue(aet_ok)
        self.assertTrue(np.isfinite(aet_p) and abs(aet_p - 1.0) < 1e-12)

        motif_bits = np.tile(np.array([1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0], dtype=np.uint8), 2731)[:32768]
        _, _, ser_p = serial_test(motif_bits)
        self.assertTrue(np.all(np.isfinite(ser_p)))
        self.assertEqual(serial_test(motif_bits, patternlen=2), (False, None, [0.0, 0.0]))

    def test_sample_dataset_matches_published_outputs(self):
        sample_csv = os.path.join(REPO_ROOT, "sample_dataset", "sample_dataset.csv")
        ref_afrl_csv = os.path.join(REPO_ROOT, "output_sample", "AFRL_detection", "AFRL_detection.csv")
        ref_hedge_csv = os.path.join(REPO_ROOT, "output_sample", "HEDGE_detection", "HEDGE_detection.csv")
        self.assertTrue(os.path.isfile(sample_csv))

        data = np.loadtxt(sample_csv, delimiter=",", dtype=np.uint8)
        self.assertEqual(data.shape, (20, 4096))

        afrl_preds = [int(AFRL_test(row)) for row in data]
        hedge_preds = [int(HEDGE_test(row)) for row in data]

        # Rows 0..9 = Unencrypted (expect 8/10 = 0), Rows 10..19 = Encrypted (expect 10/10 = 1)
        self.assertEqual(sum(p == 0 for p in afrl_preds[:10]), 8)
        self.assertEqual(sum(p == 1 for p in afrl_preds[10:]), 10)
        self.assertEqual(sum(p == 0 for p in hedge_preds[:10]), 8)
        self.assertEqual(sum(p == 1 for p in hedge_preds[10:]), 10)

        with open(ref_afrl_csv, "r", encoding="utf-8") as f:
            ref_afrl = [int(line.strip()) for line in f if line.strip().isdigit()]
        with open(ref_hedge_csv, "r", encoding="utf-8") as f:
            ref_hedge = [int(line.strip()) for line in f if line.strip().isdigit()]
        self.assertEqual(afrl_preds, ref_afrl)
        self.assertEqual(hedge_preds, ref_hedge)


class TestStage3TrainableDetectorsRoundTrip(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(777)
        self.frag_len = 512
        self.n_per_class = 24
        # Easy synthetic separation: uniform bytes vs biased structured ASCII/low-byte payloads
        self.unenc_tr = rng.integers(32, 127, size=(self.n_per_class, self.frag_len), dtype=np.uint8)
        self.enc_tr = rng.integers(0, 256, size=(self.n_per_class, self.frag_len), dtype=np.uint8)
        self.unenc_te = rng.integers(32, 127, size=(8, self.frag_len), dtype=np.uint8)
        self.enc_te = rng.integers(0, 256, size=(8, self.frag_len), dtype=np.uint8)
        self.test_block = np.vstack([self.unenc_te, self.enc_te])
        self.test_labels = np.array([0] * 8 + [1] * 8, dtype=np.int64)

    def test_encod_train_save_load_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            u_tr, e_tr = os.path.join(tmp, "u_tr.csv"), os.path.join(tmp, "e_tr.csv")
            u_te, e_te = os.path.join(tmp, "u_te.csv"), os.path.join(tmp, "e_te.csv")
            mdl_path = os.path.join(tmp, "encod_test.npz")
            _write_uint8_csv(u_tr, self.unenc_tr)
            _write_uint8_csv(e_tr, self.enc_tr)
            _write_uint8_csv(u_te, self.unenc_te)
            _write_uint8_csv(e_te, self.enc_te)

            res = train_encod_model(
                unenc_train_csv=u_tr,
                enc_train_csv=e_tr,
                save_model_path=mdl_path,
                arch_name="BinaryAll_SELU",
                scaler_mode="minmax",
                epochs=4,
                batch_size=8,
                learning_rate=1e-3,
                val_ratio=0.2,
                early_stop_patience=4,
                test_unenc_csv=u_te,
                test_enc_csv=e_te,
                seed=42,
            )
            self.assertFalse(res["cancelled"])
            self.assertTrue(os.path.isfile(mdl_path))
            summary = inspect_encod_model_summary(mdl_path)
            self.assertIn("BinaryAll_SELU", summary)

            loaded = load_encod_model(mdl_path)
            preds = predict_encod_batch(self.test_block, loaded)
            self.assertEqual(preds.shape, (16,))
            self.assertTrue(set(np.unique(preds)).issubset({0, 1}))
            acc = float(np.mean(preds == self.test_labels))
            self.assertGreaterEqual(acc, 0.90)

    def test_bflcp_train_save_load_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            u_tr, e_tr = os.path.join(tmp, "u_tr.csv"), os.path.join(tmp, "e_tr.csv")
            u_te, e_te = os.path.join(tmp, "u_te.csv"), os.path.join(tmp, "e_te.csv")
            mdl_path = os.path.join(tmp, "bflcp_test.npz")
            _write_uint8_csv(u_tr, self.unenc_tr)
            _write_uint8_csv(e_tr, self.enc_tr)
            _write_uint8_csv(u_te, self.unenc_te)
            _write_uint8_csv(e_te, self.enc_te)

            res = train_bflcp_model(
                unenc_train_csv=u_tr,
                enc_train_csv=e_tr,
                save_model_path=mdl_path,
                variant="BFLCp_270",
                scaler_mode="standard",
                epochs=4,
                batch_size=8,
                learning_rate=1e-3,
                val_ratio=0.2,
                early_stop_patience=4,
                test_unenc_csv=u_te,
                test_enc_csv=e_te,
                cpu_percent=10,
                seed=42,
            )
            self.assertFalse(res["cancelled"])
            self.assertTrue(os.path.isfile(mdl_path))
            summary = inspect_bflcp_model_summary(mdl_path)
            self.assertIn("BFLCp_270", summary)

            loaded = load_bflcp_model(mdl_path)
            preds = predict_bflcp_batch(self.test_block, loaded, pool=None)
            self.assertEqual(preds.shape, (16,))
            self.assertTrue(set(np.unique(preds)).issubset({0, 1}))
            acc = float(np.mean(preds == self.test_labels))
            self.assertGreaterEqual(acc, 0.90)

    def test_triumvir_train_save_load_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            u_tr, e_tr = os.path.join(tmp, "u_tr.csv"), os.path.join(tmp, "e_tr.csv")
            u_te, e_te = os.path.join(tmp, "u_te.csv"), os.path.join(tmp, "e_te.csv")
            mdl_path = os.path.join(tmp, "triumvir_test.npz")
            _write_uint8_csv(u_tr, self.unenc_tr)
            _write_uint8_csv(e_tr, self.enc_tr)
            _write_uint8_csv(u_te, self.unenc_te)
            _write_uint8_csv(e_te, self.enc_te)

            res = train_triumvir_model(
                unenc_train_csv=u_tr,
                enc_train_csv=e_tr,
                save_model_path=mdl_path,
                variant="Triumvir_Fast",
                scaler_mode="standard",
                epochs=3,
                batch_size=8,
                learning_rate=1e-3,
                val_ratio=0.2,
                early_stop_patience=3,
                test_unenc_csv=u_te,
                test_enc_csv=e_te,
                cpu_percent=10,
                seed=42,
            )
            self.assertFalse(res["cancelled"])
            self.assertTrue(os.path.isfile(mdl_path))
            summary = inspect_triumvir_model_summary(mdl_path)
            self.assertIn("Triumvir_Fast", summary)

            loaded = load_triumvir_model(mdl_path)
            self.assertEqual(len(loaded["temperatures"]), 3)
            for t_val in loaded["temperatures"]:
                self.assertTrue(0.1 <= float(t_val) <= 10.0)
            preds = predict_triumvir_batch(self.test_block, loaded, pool=None)
            self.assertEqual(preds.shape, (16,))
            self.assertTrue(set(np.unique(preds)).issubset({0, 1}))
            acc = float(np.mean(preds == self.test_labels))
            self.assertGreaterEqual(acc, 0.90)

    def test_mismatched_lengths_and_empty_header_csv_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_csv = os.path.join(tmp, "empty.csv")
            hdr_only = os.path.join(tmp, "header_only.csv")
            with open(empty_csv, "w", encoding="utf-8"):
                pass
            with open(hdr_only, "w", encoding="utf-8") as f:
                f.write("b0,b1,b2,b3\n")

            with self.assertRaises(ValueError):
                list(iter_uint8_csv_chunks(empty_csv, chunk_size=10))
            self.assertEqual(list(iter_uint8_csv_chunks(hdr_only, chunk_size=10)), [])

            # Header edge cases: mixed numeric/text, PEP 515 underscore-digits, and pandas 0..W-1 headers
            for hdr_line, n_cols in (
                ("0,b1,b2,b3\n", 4),
                ("1_1,1_2,1_3,1_4\n", 4),
                (",".join(str(i) for i in range(260)) + "\n", 260),
            ):
                p_hdr = os.path.join(tmp, f"hdr_{n_cols}.csv")
                with open(p_hdr, "w", encoding="utf-8") as f:
                    f.write(hdr_line)
                    f.write(",".join(["10"] * n_cols) + "\n")
                skip, width = detect_header_and_frag_width(p_hdr)
                self.assertEqual((skip, width), (1, n_cols), f"Header detection failed for {hdr_line.strip()[:20]}")

            u256 = os.path.join(tmp, "u256.csv")
            e128 = os.path.join(tmp, "e128.csv")
            e256 = os.path.join(tmp, "e256.csv")
            rng = np.random.default_rng(11)
            _write_uint8_csv(u256, rng.integers(32, 127, size=(6, 256), dtype=np.uint8))
            _write_uint8_csv(e128, rng.integers(0, 256, size=(6, 128), dtype=np.uint8))
            _write_uint8_csv(e256, rng.integers(0, 256, size=(6, 256), dtype=np.uint8))

            with self.assertRaises(ValueError):
                train_encod_model(u256, e128, os.path.join(tmp, "e.npz"), epochs=1, batch_size=2)
            with self.assertRaises(ValueError):
                train_bflcp_model(u256, e128, os.path.join(tmp, "b.npz"), epochs=1, batch_size=2, cpu_percent=10)
            with self.assertRaises(ValueError):
                train_triumvir_model(u256, e128, os.path.join(tmp, "t.npz"), epochs=1, batch_size=2, cpu_percent=10)

            missing_csv = os.path.join(tmp, "does_not_exist.csv")
            with self.assertRaises(FileNotFoundError):
                train_encod_model(u256, e256, os.path.join(tmp, "e2.npz"), test_unenc_csv=missing_csv, test_enc_csv=e256, epochs=1, batch_size=2)
            with self.assertRaises(FileNotFoundError):
                train_bflcp_model(u256, e256, os.path.join(tmp, "b2.npz"), test_unenc_csv=missing_csv, test_enc_csv=e256, epochs=1, batch_size=2, cpu_percent=10)
            with self.assertRaises(FileNotFoundError):
                train_triumvir_model(u256, e256, os.path.join(tmp, "t2.npz"), test_unenc_csv=missing_csv, test_enc_csv=e256, epochs=1, batch_size=2, cpu_percent=10)

            # BatchNorm1d guard: n_train < 2 must fail cleanly instead of skipping every epoch
            bn_mlp = SequentialMLP([LinearLayer(4, 2), BatchNorm1dLayer(2)])
            with self.assertRaises(ValueError):
                bn_mlp.train_loop(
                    np.zeros((1, 4), dtype=np.float32),
                    np.array([0], dtype=np.int64),
                    np.zeros((1, 4), dtype=np.float32),
                    np.array([1], dtype=np.int64),
                    epochs=1,
                    batch_size=2,
                )

    def test_dynamic_detection_registry_extensibility(self):
        import MainGui

        custom_key = "MyDetector"
        try:
            MainGui.DETECTION_METHODS_REGISTRY[custom_key] = {
                "name": "Custom Byte-Statistics Detector (1 = Encrypted, 0 = Unencrypted)",
                "func": AFRL_test,
                "requires_model": False,
                "header": "MyDet_encrypted",
                "description": "Custom detector over raw uint8 byte fragments.",
            }
            radios = MainGui.build_detection_method_radios()
            keys = [row[0].Key for row in radios]
            radio_key = MainGui.detection_method_radio_key(custom_key)
            self.assertIn(radio_key, keys)
            self.assertEqual(MainGui.resolve_selected_detection_method({radio_key: True}), custom_key)
        finally:
            MainGui.DETECTION_METHODS_REGISTRY.pop(custom_key, None)

    def test_spawn_multiprocessing_pool_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            u_tr, e_tr = os.path.join(tmp, "u_tr.csv"), os.path.join(tmp, "e_tr.csv")
            _write_uint8_csv(u_tr, self.unenc_tr)
            _write_uint8_csv(e_tr, self.enc_tr)

            b_path = os.path.join(tmp, "b_pool.npz")
            t_path = os.path.join(tmp, "t_pool.npz")
            train_bflcp_model(u_tr, e_tr, b_path, variant="BFLCp_270", epochs=2, batch_size=8, val_ratio=0.2, early_stop_patience=2, cpu_percent=10, seed=42)
            train_triumvir_model(u_tr, e_tr, t_path, variant="Triumvir_Fast", epochs=2, batch_size=8, val_ratio=0.2, early_stop_patience=2, cpu_percent=10, seed=42)

            b_mdl = load_bflcp_model(b_path)
            t_mdl = load_triumvir_model(t_path)
            block_64 = np.vstack([self.test_block] * 4)

            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=2) as pool:
                afrl_preds = pool.map(AFRL_test, block_64[:8])
                b_preds = predict_bflcp_batch(block_64, b_mdl, pool=pool)
                t_preds = predict_triumvir_batch(block_64[:32], t_mdl, pool=pool)

            self.assertEqual(len(afrl_preds), 8)
            self.assertEqual(b_preds.shape, (64,))
            self.assertEqual(t_preds.shape, (32,))


class TestStage4CSVCombiner(unittest.TestCase):
    def test_row_and_column_concatenation(self):
        with tempfile.TemporaryDirectory() as tmp:
            f1 = os.path.join(tmp, "a.csv")
            f2 = os.path.join(tmp, "b.csv")
            f_col = os.path.join(tmp, "c.csv")
            out_rows = os.path.join(tmp, "merged_rows.csv")
            out_cols = os.path.join(tmp, "merged_cols.csv")

            with open(f1, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows([["c1", "c2"], [1, 2], [3, 4]])
            with open(f2, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows([["c1", "c2"], [5, 6], [7, 8]])
            with open(f_col, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows([["c3"], [9], [10]])

            win = _DummyWindow()
            with patch("combine.psg.popup"), patch("combine.psg.popup_error"):
                ok_r = concatenate_rows_gui(win, [f1, f2], out_rows, chunk_size=2, header=True)
                ok_c = concatenate_columns_gui(win, [f1, f_col], out_cols, chunk_size=2, header=True)

            self.assertTrue(ok_r)
            self.assertTrue(ok_c)

            with open(out_rows, "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows, [["c1", "c2"], ["1", "2"], ["3", "4"], ["5", "6"], ["7", "8"]])

            with open(out_cols, "r", encoding="utf-8") as f:
                cols = list(csv.reader(f))
            self.assertEqual(cols, [["c1", "c2", "c3"], ["1", "2", "9"], ["3", "4", "10"]])

    def test_same_file_overwrite_guard_and_trailing_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            f1 = os.path.join(tmp, "a.csv")
            f2 = os.path.join(tmp, "b.csv")
            out_cols = os.path.join(tmp, "merged_cols.csv")

            orig_content = "c1,c2\n1,2\n3,4\n\n"
            with open(f1, "w", newline="", encoding="utf-8") as f:
                f.write(orig_content)
            with open(f2, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows([["c3"], [9], [10]])

            win = _DummyWindow()
            with patch("combine.psg.popup"), patch("combine.psg.popup_error"):
                ok_row_same = concatenate_rows_gui(win, [f1, f1], f1, chunk_size=2, header=True)
                ok_col_same = concatenate_columns_gui(win, [f1, f2], f1, chunk_size=2, header=True)
                ok_col_blank = concatenate_columns_gui(win, [f1, f2], out_cols, chunk_size=2, header=True)

            self.assertFalse(ok_row_same)
            self.assertFalse(ok_col_same)
            with open(f1, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), orig_content)
            self.assertTrue(ok_col_blank)
            with open(out_cols, "r", encoding="utf-8") as f:
                self.assertEqual(list(csv.reader(f)), [["c1", "c2", "c3"], ["1", "2", "9"], ["3", "4", "10"]])


class TestPackagingMetadata(unittest.TestCase):
    def test_pyproject_toml_and_entry_point(self):
        pyproject_path = os.path.join(REPO_ROOT, "pyproject.toml")
        req_path = os.path.join(REPO_ROOT, "requirements.txt")
        self.assertTrue(os.path.isfile(pyproject_path))

        try:
            import tomllib
        except ImportError:
            self.skipTest("tomllib requires Python 3.11+")

        with open(pyproject_path, "rb") as f:
            cfg = tomllib.load(f)

        proj = cfg["project"]
        self.assertEqual(proj["name"], "afrl-studio")
        self.assertTrue(proj["version"].startswith("1.7"))
        self.assertEqual(proj["scripts"]["afrl-studio"], "MainGui:main")

        with open(req_path, "r", encoding="utf-8") as f:
            req_lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
        self.assertEqual(proj["dependencies"], req_lines)

        import MainGui
        self.assertTrue(callable(MainGui.main))
        self.assertTrue(os.path.isfile(MainGui.resource_path(os.path.join("icons", "main_icon.png"))))

    def test_pyinstaller_spec_paths_and_hiddenimports(self):
        spec_path = os.path.join(REPO_ROOT, "AFRL_Studio.spec")
        self.assertTrue(os.path.isfile(spec_path))
        with open(spec_path, "r", encoding="utf-8") as f:
            spec_src = f.read()

        tree = ast.parse(spec_src)
        pathex_vals, hidden_vals = [], []
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "pathex":
                pathex_vals = ast.literal_eval(node.value)
            elif isinstance(node, ast.keyword) and node.arg == "hiddenimports":
                hidden_vals = ast.literal_eval(node.value)

        self.assertTrue(len(pathex_vals) > 0)
        for p in pathex_vals:
            self.assertTrue(os.path.isdir(os.path.join(REPO_ROOT, p)), f"Missing spec pathex dir: {p}")

        self.assertTrue(len(hidden_vals) > 0)
        for mod_name in hidden_vals:
            importlib.import_module(mod_name)

        self.assertIn("__pycache__", spec_src)

    def test_python39_ast_and_tracked_docs_hygiene(self):
        py_files = [
            os.path.join(REPO_ROOT, "MainGui.py"),
            *glob.glob(os.path.join(REPO_ROOT, "fragment_extractor", "*.py")),
            *glob.glob(os.path.join(REPO_ROOT, "feature_extractor", "**", "*.py"), recursive=True),
            *glob.glob(os.path.join(REPO_ROOT, "combine_csv", "*.py")),
            *glob.glob(os.path.join(REPO_ROOT, "sample_dataset", "*.py")),
            os.path.join(REPO_ROOT, "tests", "test_afrl_studio.py"),
        ]
        self.assertGreater(len(py_files), 10)
        for p in py_files:
            with open(p, "r", encoding="utf-8") as f:
                src = f.read()
            if os.path.abspath(p) != os.path.abspath(__file__):
                self.assertNotIn(".bit_count(", src, f"Python 3.10+ bit_count found in {p}")
                self.assertNotIn("weights_only=False", src, f"Unsafe torch.load found in {p}")

        with open(os.path.join(REPO_ROOT, "README.md"), "r", encoding="utf-8") as f:
            readme_txt = f.read()
        self.assertNotIn("pyinstaller.txt", readme_txt)
        self.assertFalse(os.path.exists(os.path.join(REPO_ROOT, "main_icon.ico")))

        try:
            import tomllib
        except ImportError:
            return
        with open(os.path.join(REPO_ROOT, "pyproject.toml"), "rb") as f:
            cfg = tomllib.load(f)
        sdist_inc = cfg["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
        self.assertIn("/trained_models/**", sdist_inc)


if __name__ == "__main__":
    unittest.main()
