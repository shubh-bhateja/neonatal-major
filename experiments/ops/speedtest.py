"""Time one CNN train step with/without augmentation, and check device placement."""
import time, numpy as np, gpu, tensorflow as tf
L = tf.keras.layers
print('logical GPUs', tf.config.list_logical_devices('GPU'))
X = np.random.randint(0, 255, (512, 224, 224, 3), np.uint8); Y = np.random.rand(512).astype(np.float32)
def make(aug):
    i = tf.keras.Input((224, 224, 3)); x = i
    if aug: x = tf.keras.Sequential([L.RandomFlip('horizontal_and_vertical'), L.RandomRotation(.5, fill_mode='reflect'), L.RandomZoom((-.15, .1), fill_mode='reflect')])(x)
    x = L.Rescaling(1/255.)(x)
    for f in (32, 64, 128, 128):
        x = L.Activation('relu')(L.BatchNormalization()(L.Conv2D(f, 3, padding='same')(x))); x = L.MaxPooling2D()(x)
    m = tf.keras.Model(i, L.Dense(1)(L.GlobalAveragePooling2D()(x))); m.compile('adam', 'mse', jit_compile=False); return m
d = tf.data.Dataset.from_tensor_slices((X, Y)).batch(32, drop_remainder=True).prefetch(2)
for aug in (False, True):
    m = make(aug); m.fit(d, epochs=1, verbose=0); t = time.time(); m.fit(d, epochs=2, verbose=0)
    print(f'aug={aug}: {(time.time()-t)/32*1000:.0f} ms/step', flush=True)
