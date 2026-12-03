"""CPU-only policy shared by every single-structure ML tool."""

import json
import os


def cpu_environment():
    # Set this before importing TensorFlow or NumPy, including direct tool calls.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["PYTHONNOUSERSITE"] = "1"
    allocated = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    threads = int(os.environ.get("ML_CPU_THREADS", str(allocated)))
    if allocated < 1 or not 1 <= threads <= allocated:
        raise ValueError("ML_CPU_THREADS must be positive and <= SLURM_CPUS_PER_TASK")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(threads)
    os.environ["TF_NUM_INTRAOP_THREADS"] = str(threads)
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    return threads


def configure_tensorflow():
    threads = cpu_environment()
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    if tf.config.get_visible_devices("GPU"):
        raise RuntimeError("CPU-only policy failed: TensorFlow still exposes a GPU")
    return tf, threads


cpu_environment()

if __name__ == "__main__":
    tf, threads = configure_tensorflow()
    with tf.device("/CPU:0"):
        result = tf.reduce_sum(tf.constant([1.0, 2.0]))
    if "CPU:" not in result.device or float(result.numpy()) != 3.0:
        raise RuntimeError("TensorFlow CPU preflight failed")
    print(json.dumps({"status": "CPU_PRECHECK_PASSED", "ml_cpu_threads": threads,
                      "visible_gpus": [], "tensor_device": result.device}), flush=True)
