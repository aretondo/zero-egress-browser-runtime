"""
Exportador Oficial de Modelo de Melanoma Auto-Contido (Self-Contained ONNX) com Self-Contained Protobuf Metadata
Zero-Egress Browser Runtime — Proadi-SUS Imaging Bank • Hospital Israelita Albert Einstein

Este script:
1. Reconstrói a arquitetura EfficientNet-B4 ou carrega o arquivo .h5 com pesos treinados.
2. Adiciona camada Softmax para fornecer probabilidades normalizadas [0, 1].
3. Converte para formato ONNX (opset 17).
4. Enxerta metadados clínicos e operacionais RNDS (classes Softmax, SNOMED-CT, RadLex, LOINC, thresholds).
5. Valida o modelo resultante com inferência de sanidade.
"""

import os
import sys
import numpy as np

# Path Configuration (override via MELANOMA_WEIGHTS_H5 environment variable)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_H5 = os.environ.get(
    "MELANOMA_WEIGHTS_H5",
    os.path.join(BASE_DIR, "weights", "melanoma_efficientnetb4.h5"),
)

OUT_MODELS_DIR = os.path.join(BASE_DIR, "static", "models")
os.makedirs(OUT_MODELS_DIR, exist_ok=True)
OUT_MELANOMA_ONNX = os.path.join(OUT_MODELS_DIR, "melanoma_clinical_selfcontained.onnx")


def build_melanoma_classifier(num_classes=4, input_shape=(380, 380, 3)):
    import tensorflow as tf
    from tensorflow.keras import Model, Input
    from tensorflow.keras.layers import Dense, BatchNormalization, ReLU, Dropout, Softmax
    from tensorflow.keras.applications import EfficientNetB4

    inputs = Input(shape=input_shape, name="input_image")
    backbone = EfficientNetB4(weights=None, include_top=False, pooling='avg', input_shape=input_shape)
    x = backbone(inputs)

    x = Dense(1024, name="dense_1024")(x)
    x = BatchNormalization(name="bn_1")(x)
    x = ReLU(name="relu_1")(x)
    x = Dropout(0.4, name="dropout_1")(x)

    x = Dense(512, name="dense_512")(x)
    x = BatchNormalization(name="bn_2")(x)
    x = ReLU(name="relu_2")(x)
    x = Dropout(0.3, name="dropout_2")(x)

    logits = Dense(num_classes, name="logits")(x)
    probabilities = Softmax(name="clinical_probabilities")(logits)

    model = Model(inputs=inputs, outputs=probabilities, name="MelanomaClinicalClassifier")
    return model


def main():
    print("=" * 75)
    print(" Exportador de Modelo de Melanoma Auto-Contido (Self-Contained ONNX)")
    print(" Zero-Egress Browser Runtime — Proadi-SUS Imaging Bank")
    print("=" * 75)

    if not os.path.exists(WEIGHTS_H5):
        print(f"[!] Erro: Arquivo de pesos .h5 não encontrado em:\n    {WEIGHTS_H5}")
        sys.exit(1)

    print(f"\n[1/5] Carregando pesos Keras do checkpoint:")
    print(f"      {WEIGHTS_H5} ({os.path.getsize(WEIGHTS_H5) / (1024*1024):.2f} MB)")

    import tensorflow as tf
    import tf2onnx
    import onnx
    from onnx import helper, TensorProto

    # Tenta carregar modelo completo ou carrega via topologia
    model = None
    try:
        raw_model = tf.keras.models.load_model(WEIGHTS_H5, compile=False)
        print("      [OK] Modelo Keras carregado diretamente via load_model.")
        # Se saída for logits (sem softmax), anexa Softmax
        if not any("Softmax" in layer.__class__.__name__ for layer in raw_model.layers):
            print("      [+] Anexando camada Softmax aos logits de saída...")
            probs = tf.keras.layers.Softmax(name="clinical_probabilities")(raw_model.output)
            model = tf.keras.Model(inputs=raw_model.input, outputs=probs, name="MelanomaClinicalClassifier")
        else:
            model = raw_model
    except Exception as e:
        print(f"      [Aviso] Falha ao carregar modelo diretamente ({e}). Construindo arquitetura e carregando pesos...")
        model = build_melanoma_classifier(num_classes=4, input_shape=(380, 380, 3))
        # Remove a última camada de softmax temporariamente se weights_h5 tiver shape de logits
        try:
            model.load_weights(WEIGHTS_H5, by_name=True)
            print("      [OK] Pesos carregados por nome na arquitetura com sucesso.")
        except Exception as e2:
            print(f"      [!] Falha ao carregar pesos: {e2}")
            # Tenta sem o softmax
            base_model = tf.keras.Model(inputs=model.input, outputs=model.get_layer("logits").output)
            base_model.load_weights(WEIGHTS_H5)
            probs = tf.keras.layers.Softmax(name="clinical_probabilities")(base_model.output)
            model = tf.keras.Model(inputs=base_model.input, outputs=probs)
            print("      [OK] Pesos carregados nos logits e Softmax anexado.")

    model.summary()

    print(f"\n[2/5] Convertendo Keras -> ONNX (opset 17)...")
    spec = (tf.TensorSpec((1, 380, 380, 3), tf.float32, name="input_image"),)
    onnx_model, _ = tf2onnx.convert.from_keras(
        model,
        input_signature=spec,
        opset=17
    )
    print("      [OK] Conversão tf2onnx concluída.")

    print(f"\n[3/5] Injetando Self-Contained Technical Metadata...")
    metadata = {
        "model_name": "Melanoma-Clinical-EfficientNetB4",
        "version": "1.0.0",
        "description": "Classificador e triagem oncodermatológica de lesões cutâneas em 4 classes clínicas (fotos macro de smartphone) via EfficientNet-B4",
        "modality": "XC,DM",
        "body_part": "SKIN",
        "dimensionality": "2D",
        "preferred_ep": "webgpu,webgl,wasm",
        "input_tensor_name": "input_image",
        "input_shape": "1,380,380,3",
        "input_normalization": "imagenet",
        "output_probabilities_name": onnx_model.graph.output[0].name,
        "classes": "suspeita-melanoma,suspeita-pre-malignidade,suspeita-carcinoma,sem-suspeita-cancer",
        "radlex_codes": "RID38870,RID38871,RID38872,RID38873",
        "loinc_codes": "95655-7",
        "thresholds": "0.50,0.40,0.50,0.50",
        "snomed_ct_codes": "2092003,400010006,254701007,102957003",
        "institution": "Hospital Israelita Albert Einstein - Proadi-SUS",
        "project": "Banco de Imagens e Algoritmos RNDS (2027-2029)"
    }

    del onnx_model.metadata_props[:]
    for k, v in metadata.items():
        entry = onnx_model.metadata_props.add()
        entry.key = k
        entry.value = v

    print(f"      [OK] {len(metadata)} propriedades padronizadas enxertadas com sucesso.")

    print(f"\n[4/5] Salvando modelo auto-contido:")
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, OUT_MELANOMA_ONNX)
    size_mb = os.path.getsize(OUT_MELANOMA_ONNX) / (1024 * 1024)
    print(f"      [OK] Arquivo gerado: {OUT_MELANOMA_ONNX} ({size_mb:.2f} MB)")

    print(f"\n[5/5] Teste de Sanidade de Inferência (ONNX Runtime)...")
    import onnxruntime as ort
    session = ort.InferenceSession(OUT_MELANOMA_ONNX, providers=["CPUExecutionProvider"])
    test_input = np.random.uniform(0.0, 1.0, size=(1, 380, 380, 3)).astype(np.float32)
    # Aplica normalização ImageNet
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    test_input = (test_input - mean) / std

    in_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name
    out = session.run([out_name], {in_name: test_input})[0]
    probs = out[0]
    class_names = metadata["classes"].split(",")

    print(f"      Saída do teste (Input Shape: {test_input.shape} -> Output Shape: {out.shape}):")
    for name, p in zip(class_names, probs):
        print(f"        • {name:26s}: {p*100:6.2f}%")
    print(f"      Soma das Probabilidades: {np.sum(probs):.4f} (Deve ser 1.0)")

    print("\n" + "=" * 75)
    print(" [SUCESSO] Modelo de Melanoma exportado e pronto para o UniversalEdgeEngine!")
    print("=" * 75)


if __name__ == "__main__":
    main()
