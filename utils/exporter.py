import os
import tensorflow as tf

class ModelExporter:
    """Utility class to export Keras models to TFLite and ONNX formats for edge/mobile deployment."""

    @staticmethod
    def export_to_tflite(model_path: str, output_tflite_path: str) -> str:
        """Converts saved Keras model (.keras or SavedModel) to TFLite model."""
        os.makedirs(os.path.dirname(output_tflite_path), exist_ok=True)
        model = tf.keras.models.load_model(model_path)
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS,
        ]
        converter._experimental_lower_tensor_list_ops = False
        tflite_model = converter.convert()

        with open(output_tflite_path, "wb") as f:
            f.write(tflite_model)

        print(f"Successfully exported TFLite model to: {output_tflite_path}")
        return output_tflite_path

    @staticmethod
    def export_to_onnx(model_path: str, output_onnx_path: str) -> str:
        """Converts saved Keras model to ONNX format using tf2onnx if available."""
        try:
            # pyrefly: ignore [missing-import]
            import tf2onnx
            os.makedirs(os.path.dirname(output_onnx_path), exist_ok=True)
            model = tf.keras.models.load_model(model_path)
            input_signature = [tf.TensorSpec(model.inputs[0].shape, model.inputs[0].dtype, name="input_landmarks")]
            onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=input_signature, opset=13)
            with open(output_onnx_path, "wb") as f:
                f.write(onnx_model.SerializeToString())
            print(f"Successfully exported ONNX model to: {output_onnx_path}")
            return output_onnx_path
        except Exception as e:
            print(f"Warning: ONNX export skipped or failed: {e}")
            return ""
