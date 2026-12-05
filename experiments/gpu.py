"""Import before building any model: caps this process's GPU memory (env GPU_MEM_MB, default 3800)
so two jobs can share t3's 3080 Ti next to the other resident process without OOM."""
import os, tensorflow as tf

for d in tf.config.list_physical_devices('GPU'):
    tf.config.set_logical_device_configuration(d, [tf.config.LogicalDeviceConfiguration(
        memory_limit=int(os.environ.get('GPU_MEM_MB', 3800)))])
