from ..base import Detector


def tf_memory_growth():
    import tensorflow as tf
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    return tf


class OpenNSFW2(Detector):
    task, name, model_id, batch_size = "nsfw", "opennsfw2", "opennsfw2==0.19.0 (Yahoo Open-NSFW)", 32
    install = ("tensorflow>=2.20,<2.22 opennsfw2[keras3]==0.19.0",)

    def load(self, device):
        import numpy as np
        tf = tf_memory_growth()
        import opennsfw2
        self.np, self.tf, self.opennsfw2 = np, tf, opennsfw2
        self.tf_device = "/GPU:0" if device == "cuda" else "/CPU:0"
        with tf.device(self.tf_device):
            self.model = opennsfw2.make_open_nsfw_model()

    def score(self, images):
        batch = self.np.stack([self.opennsfw2.preprocess_image(image, self.opennsfw2.Preprocessing.YAHOO)
                               for image in images])
        with self.tf.device(self.tf_device):
            probs = self.model(batch, training=False).numpy()
        return probs[:, 1].tolist()
