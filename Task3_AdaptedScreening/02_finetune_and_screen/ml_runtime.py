"""CPU-only numerical runtime shared by training and prediction."""

import os


def cpu_environment():
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["PYTHONNOUSERSITE"] = "1"
    threads = int(os.environ.get("ML_CPU_THREADS", os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    allocated = int(os.environ.get("SLURM_CPUS_PER_TASK", str(threads)))
    if threads < 1 or threads > allocated:
        raise ValueError("ML_CPU_THREADS must be positive and no greater than SLURM_CPUS_PER_TASK")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(threads)
    os.environ["TF_NUM_INTRAOP_THREADS"] = str(threads)
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    return threads


def configure_tensorflow():
    threads = cpu_environment()
    import tensorflow as tf
    # Also blocks Metal devices on macOS and fails if a GPU was already initialized.
    tf.config.set_visible_devices([], "GPU")
    if tf.config.get_visible_devices("GPU"):
        raise RuntimeError("GPU visibility could not be disabled")
    return tf, threads


cpu_environment()
