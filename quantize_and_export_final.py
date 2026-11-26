"""Calibrate INT16 GAN-GNN on benign validation and export RTL simulation files.

Requires NumPy and scikit-learn. Run with --data-dir pointing to the NPZ/NPY
exports and --out-dir pointing to the directory for the RTL assets.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score


SEQ_LEN = 32
N_FEATURES = 74
PURGE_WINDOWS = 31
ACT_PERCENTILE = 99.9
THRESHOLD_QUANTILE = 0.990
Q16_ONE = 1 << 16

# RTL scale name, NPZ weight key suffix, activation scales, matrix shape.
LAYERS = (
    ("GCN1_LIN", "g1", "agg1", "h1", (96, 32)),
    ("GCN2_LIN", "g2", "agg2", "h2", (96, 96)),
    ("LATENT", "l", "pool", "z", (32, 96)),
    ("DEC1", "dc1", "z", "dec1", (192, 32)),
    ("DEC2", "dc2", "dec1", "recon", (2368, 192)),
    ("DISC1", "d1", "z", "d1", (96, 32)),
    ("DISC2", "d2", "d1", "d2", (48, 96)),
    ("DISC3", "d3", "d2", "d3", (1, 48)),
)

# Name, fusion weight, signed median width, maximum coefficient shift.
SCORE_TERMS = (("REC", 0.70, 49, 48), ("CDIST", 0.20, 41, 48), ("DISC", 0.10, 17, 32))


def load_sequences(data, path):
    # The NPZ exporter uses X_test as the feature key for every split.
    x = data["X_test"]
    y = data["Y_true"]
    if x.ndim != 3 or x.shape[1:] != (SEQ_LEN, N_FEATURES) or len(x) == 0:
        raise ValueError(f"{path}: X_test must have shape [N, {SEQ_LEN}, {N_FEATURES}].")
    if y.shape != (len(x),) or not np.isin(y, (0, 1)).all():
        raise ValueError(f"{path}: Y_true must have one binary label per sequence.")
    if not np.isfinite(x).all():
        raise ValueError(f"{path}: X_test contains NaN or infinity.")
    return x, y


def calibration_sequences(path):
    # source_pcap and feature_names are object arrays in these local NPZ exports.
    with np.load(path, allow_pickle=True) as data:
        x, y = load_sequences(data, path)
        sources = data["source_pcap"]
        starts = data["sequence_start"]
        ends = data["sequence_end"]
        step = float(data["expected_step_seconds"].item())
        stride = int(data["stride"].item())
        feature_names = data["feature_names"]

    if np.any(y != 0):
        raise ValueError(f"{path}: validation must contain only benign sequences.")
    if any(column.shape != (len(x),) for column in (sources, starts, ends)):
        raise ValueError(f"{path}: source_pcap and sequence timestamps must align with X_test.")
    if not (np.isfinite(step) and step > 0 and 1 <= stride < SEQ_LEN):
        raise ValueError(f"{path}: invalid window interval or sequence stride.")
    if not np.isfinite(starts).all() or not np.allclose(
        ends - starts, (SEQ_LEN - 1) * step, atol=1e-6, rtol=0
    ):
        raise ValueError(f"{path}: sequence timestamps do not match the window interval.")

    by_source = defaultdict(list)
    for index, source in enumerate(sources):
        if not isinstance(source, str) or not source:
            raise ValueError(f"{path}: every sequence needs a source_pcap.")
        by_source[source].append(index)

    calibration = []
    offsets = np.arange(SEQ_LEN)
    for source, group in by_source.items():
        indices = np.asarray(group)
        indices = indices[np.argsort(starts[indices], kind="stable")]
        deltas = np.diff(starts[indices])
        continuous = np.isclose(deltas, stride * step, atol=1e-6, rtol=0)
        if np.any((~continuous) & (deltas < stride * step)):
            raise ValueError(f"{source}: duplicate or inconsistent sequence timestamps.")
        breaks = np.flatnonzero(~continuous) + 1

        for session, segment in enumerate(np.split(indices, breaks), start=1):
            sequences = x[segment]
            if not np.array_equal(sequences[:-1, stride:], sequences[1:, :-stride]):
                raise ValueError(f"{source} session {session}: overlapping windows disagree.")

            # Recover the covered raw windows, then split before forming new sequences.
            raw = np.concatenate(
                (sequences[0, :-stride], sequences[:, -stride:].reshape(-1, N_FEATURES))
            )
            midpoint = len(raw) // 2
            first_calibration = midpoint + PURGE_WINDOWS
            sequence_starts = np.arange(first_calibration, len(raw) - SEQ_LEN + 1, stride)
            if midpoint < SEQ_LEN or sequence_starts.size == 0:
                raise ValueError(f"{source} session {session}: too short for the validation split.")
            calibration.append(raw[sequence_starts[:, None] + offsets])
            print(
                f"{source} session {session}: {len(raw):,} covered windows, "
                f"{midpoint:,} checkpoint windows, {PURGE_WINDOWS} purged windows, "
                f"{sequence_starts.size:,} calibration sequences"
            )

    return np.concatenate(calibration), feature_names


def load_model(data_dir):
    with np.load(data_dir / "gan_gnn_weights.npz") as data:
        weights = {}
        for _, key, _, _, shape in LAYERS:
            w, b = data[f"W{key}"], data[f"b{key}"]
            if w.shape != shape or b.shape != (shape[0],):
                raise ValueError(f"Unexpected weight or bias shape for {key}.")
            weights[key] = w, b
    adj = np.load(data_dir / "feature_graph_adjacency.npy").astype(np.float64)
    with np.load(data_dir / "score_calibration.npz") as data:
        centroid = data["centroid"]
    if adj.shape != (N_FEATURES, N_FEATURES) or centroid.shape != (32,):
        raise ValueError("Unexpected adjacency or centroid shape.")
    return weights, adj, centroid


def activation_scales(x_cal, weights, adj):
    def dense(x, key):
        w, b = weights[key]
        return x @ w.T + b

    def leaky(x):
        return np.where(x >= 0, x, 0.2 * x)

    # Store magnitudes only for activations whose percentiles set an RTL scale.
    magnitudes = {
        "x": np.abs(x_cal.astype(np.float64)),
        **{
            name: np.empty((len(x_cal), *shape), dtype=np.float64)
            for name, shape in (
                ("agg1", (74, 32)), ("h1", (74, 96)), ("agg2", (74, 96)),
                ("h2", (74, 96)), ("pool", (96,)), ("z", (32,)),
                ("dec1", (192,)), ("d1", (96,)), ("d2", (48,)),
            )
        },
    }
    for index, x in enumerate(x_cal):
        agg1 = adj @ x.T
        h1 = np.maximum(0.0, dense(agg1, "g1"))
        agg2 = adj @ h1
        h2 = np.maximum(0.0, dense(agg2, "g2"))
        pool = h2.mean(axis=0)
        z = dense(pool, "l")
        dec1 = np.maximum(0.0, dense(z, "dc1"))
        d1 = leaky(dense(z, "d1"))
        d2 = leaky(dense(d1, "d2"))
        for name, value in (
            ("agg1", agg1), ("h1", h1), ("agg2", agg2), ("h2", h2),
            ("pool", pool), ("z", z), ("dec1", dec1), ("d1", d1), ("d2", d2),
        ):
            np.abs(value, out=magnitudes[name][index])

    scales = {
        name: float(np.percentile(values, ACT_PERCENTILE, overwrite_input=True)) / 32767.0 + 1e-12
        for name, values in magnitudes.items()
    }
    scales["recon"] = scales["x"]
    scales["d3"] = 1.0 / 4096.0
    return scales


def multiplier(real, max_shift=40):
    if not np.isfinite(real) or real <= 0:
        raise ValueError(f"Invalid requantization multiplier {real}.")
    for shift in range(max_shift, -1, -1):
        m0 = round(real * (1 << shift))
        if 1 <= m0 <= 65535:
            return m0, shift
    raise ValueError(f"Multiplier {real} has no nonzero 16-bit m0 at shifts 0..{max_shift}.")


def quantize(x, scale, bits):
    limit = 1 << (bits - 1)
    return np.clip(np.rint(x / scale), -limit, limit - 1).astype(f"int{bits}")


def requantize(acc, scale):
    m0, shift = scale
    rounding = (1 << (shift - 1)) if shift else 0
    return np.clip((acc.astype(np.int64) * m0 + rounding) >> shift, -32768, 32767).astype(np.int16)


def leaky_int16(x):
    negative = (x.astype(np.int32) * 6554 + 16384) >> 15
    return np.where(x < 0, negative, x).astype(np.int16)


class Int16Model:
    def __init__(self, weights, adj, centroid, s_act):
        self.s_act = s_act
        adj_scale = float(np.abs(adj).max()) / 32767.0 + 1e-12
        self.adj = quantize(adj, adj_scale, 16).astype(np.int32)
        self.centroid = quantize(centroid, s_act["z"], 16)
        x_lut = ((np.arange(256) << 8) - 32768 + 128) / 4096.0
        self.lut = np.clip(np.rint((1 - 1 / (1 + np.exp(-x_lut))) * Q16_ONE), 0, 65535).astype(np.uint16)
        self.scales = {
            "GCN1_AGG": multiplier(adj_scale * s_act["x"] / s_act["agg1"]),
            "GCN2_AGG": multiplier(adj_scale * s_act["h1"] / s_act["agg2"]),
            "POOL": multiplier(s_act["h2"] / (N_FEATURES * s_act["pool"])),
        }
        self.weights = {}
        for name, key, input_scale, output_scale, _ in LAYERS:
            w, b = weights[key]
            w_scale = float(np.abs(w).max()) / 32767.0 + 1e-12
            acc_scale = s_act[input_scale] * w_scale
            # Convert the bias to float64 before clipping to INT32_MAX.
            self.weights[key] = quantize(w, w_scale, 16).astype(np.int32), quantize(b.astype(np.float64), acc_scale, 32)
            self.scales[name] = multiplier(acc_scale / s_act[output_scale])

    def forward(self, x):
        def dense(values, key, scale):
            w, b = self.weights[key]
            # INT32 matmul and bias addition wrap just like the RTL MAC.
            return requantize(values.astype(np.int32) @ w.T + b, self.scales[scale])

        x_q = quantize(x.astype(np.float64), self.s_act["x"], 16)
        agg1 = requantize(self.adj @ x_q.T.astype(np.int32), self.scales["GCN1_AGG"])
        h1 = np.maximum(0, dense(agg1, "g1", "GCN1_LIN"))
        agg2 = requantize(self.adj @ h1.astype(np.int32), self.scales["GCN2_AGG"])
        h2 = np.maximum(0, dense(agg2, "g2", "GCN2_LIN"))
        pool = requantize(h2.sum(axis=0, dtype=np.int32), self.scales["POOL"])
        z = dense(pool, "l", "LATENT")
        dec1 = np.maximum(0, dense(z, "dc1", "DEC1"))
        recon = dense(dec1, "dc2", "DEC2")
        d1 = leaky_int16(dense(z, "d1", "DISC1"))
        d2 = leaky_int16(dense(d1, "d2", "DISC2"))
        d3 = int(dense(d2, "d3", "DISC3")[0])
        raw = (
            int(np.sum((x_q.ravel().astype(np.int64) - recon) ** 2)),
            int(np.sum((z.astype(np.int64) - self.centroid) ** 2)),
            int(self.lut[(d3 + 32768) >> 8]),
        )
        return raw, (x_q, h1, h2, z, recon, d3)


def calibrate_score(raw_cal):
    med = np.median(raw_cal, axis=0)
    mad = np.median(np.abs(raw_cal - med), axis=0)
    params = []
    for (name, weight, _, max_shift), median, deviation in zip(SCORE_TERMS, med, mad):
        # Use a one-unit floor in the raw integer domain when MAD collapses.
        robust_scale = max(1.4826 * float(deviation), 1.0)
        m0, shift = multiplier(weight * Q16_ONE / robust_scale, max_shift)
        params.append((round(float(median)), m0, shift))
        print(f"{name}: MEDIAN={round(float(median))}, MAD={deviation:g}, scale={robust_scale:g}, m0={m0}, shift={shift}")
    return params


def score_q16(raw, params):
    # Convert to Python integers before multiplication to avoid NumPy overflow.
    total = sum(max(0, ((int(value) - median) * m0) >> shift) for value, (median, m0, shift) in zip(raw, params))
    # The sum is stored in signed SCORE_W=32 in anomaly_score.sv.
    return ((total + (1 << 31)) % (1 << 32)) - (1 << 31)


def write_hex(path, values, bits):
    mask = (1 << bits) - 1
    with path.open("w", encoding="ascii", newline="\n") as f:
        f.writelines(f"{int(value) & mask:0{bits // 4}x}\n" for value in np.ravel(values))


def export_files(out, model, params, threshold, golden):
    out.mkdir(parents=True, exist_ok=True)
    for name, values in (
        ("adj_q16.mem", model.adj), ("centroid_q16.mem", model.centroid), ("sigmoid_lut.mem", model.lut),
    ):
        write_hex(out / name, values, 16)
    for key, (weights, bias) in model.weights.items():
        write_hex(out / f"w{key}_q16.mem", weights, 16)
        write_hex(out / f"b{key}_q32.mem", bias, 32)

    header = ["// INT16 calibration from the benign validation split."]
    for name, (m0, shift) in model.scales.items():
        header.append(f"parameter layer_scale_t SCALE_{name} = '{{m0: 16'd{m0}, shift: 6'd{shift}}};")
    for (name, _, width, _), (median, m0, shift) in zip(SCORE_TERMS, params):
        header.extend((
            f"parameter logic signed [{width - 1}:0] MEDIAN_{name}_RAW = {width}'sd{median};",
            f"parameter logic [31:0] W_INV_SCALE_{name}_M = 32'd{m0};",
            f"parameter logic [5:0] W_INV_SCALE_{name}_SHIFT = 6'd{shift};",
        ))
    header.append(f"parameter logic signed [SCORE_W-1:0] DEFAULT_THRESHOLD_Q16_16 = 32'sd{threshold};")
    (out / "gan_gnn_params.svh").write_text("\n".join(header) + "\n", encoding="ascii")

    for tag, (score, trace) in golden.items():
        x_q, h1, h2, z, recon, d3 = trace
        write_hex(out / f"test_x_{tag}.hex", x_q, 16)
        for name, values in (("h1", h1), ("h2", h2), ("z", z), ("rec", recon)):
            write_hex(out / f"golden_{name}_{tag}.hex", values, 16)
        write_hex(out / f"golden_meta_{tag}.hex", (d3 & 0xFFFF, score, int(score > threshold)), 32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("rtl_mem"))
    args = parser.parse_args()

    x_cal, feature_names = calibration_sequences(args.data_dir / "real_valid_data.npz")
    weights, adj, centroid = load_model(args.data_dir)
    print(f"Calibration: {len(x_cal):,} benign validation sequences")
    s_act = activation_scales(x_cal, weights, adj)
    for name, scale in s_act.items():
        print(f"s_act[{name}] = {scale:.9g}")

    model = Int16Model(weights, adj, centroid, s_act)
    raw_cal = np.asarray([model.forward(x)[0] for x in x_cal], dtype=np.int64)
    params = calibrate_score(raw_cal)
    cal_scores = np.asarray([score_q16(raw, params) for raw in raw_cal], dtype=np.int64)
    threshold = round(float(np.quantile(cal_scores, THRESHOLD_QUANTILE)))
    if threshold < 0:
        raise ValueError("The calibration threshold is negative after signed Q16.16 overflow.")
    print(f"Threshold Q0.990 = {threshold / Q16_ONE:.6f} ({threshold} in Q16.16)")

    test_path = args.data_dir / "real_test_data.npz"
    with np.load(test_path, allow_pickle=True) as test:
        x_test, y_test = load_sequences(test, test_path)
        if not np.array_equal(test["feature_names"], feature_names):
            raise ValueError("Validation and test feature names or order differ.")
    if len(np.unique(y_test)) != 2:
        raise ValueError("Test must contain both benign and attack samples to compute ROC-AUC and FPR.")
    print(f"Evaluating all {len(y_test):,} test sequences")

    scores = np.empty(len(y_test), dtype=np.int64)
    golden = {}
    for index, (x, label) in enumerate(zip(x_test, y_test)):
        raw, trace = model.forward(x)
        score = score_q16(raw, params)
        scores[index] = score
        tag = "s0_benign" if label == 0 else "s1_attack"
        if tag not in golden:
            golden[tag] = score, trace
    decisions = scores > threshold
    tn, fp, fn, tp = confusion_matrix(y_test, decisions, labels=(0, 1)).ravel()
    print(f"F1={f1_score(y_test, decisions):.6f}  ROC-AUC={roc_auc_score(y_test, scores):.6f}  FPR={fp / (fp + tn):.6%}")
    print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")

    export_files(args.out_dir, model, params, threshold, golden)
    print(f"Exported RTL memories, parameters and golden vectors to {args.out_dir}")


if __name__ == "__main__":
    main()