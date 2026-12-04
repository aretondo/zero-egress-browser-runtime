"""
Exportador Oficial de Modelos Auto-Contidos (Self-Contained ONNX) com Self-Contained Protobuf Metadata
Zero-Egress Browser Runtime — Proadi-SUS Imaging Bank • Hospital Israelita Albert Einstein

Este script:
1. Tórax (DenseNet-169 PCAM): Enxerta nós de pós-processamento (Sigmoid nos logits,
   cálculo determinístico do escore composto de Tuberculose) e metadados padronizados
   (classes, códigos RadLex/LOINC, thresholds de Youden e preferência Tri-Tier).
2. Neuro (DeepCTE3D U-Net): Enxerta metadados 3D oficiais (classes anatômicas,
   códigos RadLex, limiares de segmentação e preferência direta WASM SIMD).
"""

import os
import sys
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LUANA_SRC_ONNX = os.environ.get(
    "THORAX_SRC_ONNX",
    os.path.join(BASE_DIR, "weights", "thorax_densenet169_raw.onnx"),
)
NEURO_SRC_ONNX = os.environ.get(
    "NEURO_SRC_ONNX",
    os.path.join(BASE_DIR, "weights", "neuro_deepcte3d_raw.onnx"),
)

OUT_MODELS_DIR = os.path.join(BASE_DIR, "static", "models")
os.makedirs(OUT_MODELS_DIR, exist_ok=True)

OUT_TORAX_ONNX = os.path.join(OUT_MODELS_DIR, "torax_cxr_selfcontained.onnx")
OUT_NEURO_ONNX = os.path.join(OUT_MODELS_DIR, "neuro_ct_selfcontained.onnx")


def build_self_contained_torax():
    print(f"\n[+] Processando Modelo de Tórax (Thorax 2D DenseNet-169+PCAM)...")
    print(f"    Origem: {LUANA_SRC_ONNX}")
    if not os.path.exists(LUANA_SRC_ONNX):
        raise FileNotFoundError(f"Modelo base de Tórax não encontrado: {LUANA_SRC_ONNX}")

    model = onnx.load(LUANA_SRC_ONNX)
    graph = model.graph

    # 1. Pós-processamento no Grafo:
    # A saída original é 'logits' com shape [1, 9].
    # Vamos adicionar nós para:
    # a) Sigmoid(logits) -> 'probabilities_9'
    # b) Extrair Opacidade (índice 6) e Lesão Pulmonar (índice 7)
    # c) Calcular S_TB = 0.65 * P_lesao + 0.35 * P_opac
    # d) Concat([probabilities_9, S_TB], axis=1) -> 'clinical_probabilities' [1, 10]

    # Cria nó Sigmoid
    prob_9_node = helper.make_node(
        "Sigmoid",
        inputs=["logits"],
        outputs=["probabilities_9"],
        name="PostProc_Sigmoid"
    )

    # Constantes para fatiar índices 6 e 7
    idx_opac = helper.make_tensor("idx_opac", TensorProto.INT64, [1], [6])
    idx_lesao = helper.make_tensor("idx_lesao", TensorProto.INT64, [1], [7])
    weight_opac = helper.make_tensor("weight_opac", TensorProto.FLOAT, [1, 1], [0.35])
    weight_lesao = helper.make_tensor("weight_lesao", TensorProto.FLOAT, [1, 1], [0.65])
    axis_1 = helper.make_tensor("axis_1", TensorProto.INT64, [], [1])

    # Nós Gather para isolar P_opac e P_lesao
    gather_opac_node = helper.make_node(
        "Gather",
        inputs=["probabilities_9", "idx_opac"],
        outputs=["p_opac_raw"],
        name="Gather_Opacidade",
        axis=1
    )
    gather_lesao_node = helper.make_node(
        "Gather",
        inputs=["probabilities_9", "idx_lesao"],
        outputs=["p_lesao_raw"],
        name="Gather_Lesao",
        axis=1
    )

    # Multiplicações ponderadas
    mul_opac_node = helper.make_node(
        "Mul",
        inputs=["p_opac_raw", "weight_opac"],
        outputs=["weighted_opac"],
        name="Mul_Opacidade"
    )
    mul_lesao_node = helper.make_node(
        "Mul",
        inputs=["p_lesao_raw", "weight_lesao"],
        outputs=["weighted_lesao"],
        name="Mul_Lesao"
    )

    # Soma para gerar o Score de TB
    add_tb_node = helper.make_node(
        "Add",
        inputs=["weighted_lesao", "weighted_opac"],
        outputs=["score_tb"],
        name="Add_Score_Tuberculose"
    )

    # Concatena as 9 probabilidades elementares com o escore composto de TB
    concat_node = helper.make_node(
        "Concat",
        inputs=["probabilities_9", "score_tb"],
        outputs=["clinical_probabilities"],
        name="Concat_Clinical_Probabilities",
        axis=1
    )

    # Adiciona os novos tensores de inicialização
    graph.initializer.extend([idx_opac, idx_lesao, weight_opac, weight_lesao, axis_1])

    # Adiciona os novos nós ao grafo
    graph.node.extend([
        prob_9_node,
        gather_opac_node,
        gather_lesao_node,
        mul_opac_node,
        mul_lesao_node,
        add_tb_node,
        concat_node
    ])

    # Ajusta as saídas do grafo:
    # Saída 1: 'clinical_probabilities' [1, 10]
    # Saída 2: 'maps' [1, 9, 16, 16] (Heatmaps de atenção espacial)
    output_probs = helper.make_tensor_value_info(
        "clinical_probabilities",
        TensorProto.FLOAT,
        [1, 10]
    )
    output_maps = [o for o in graph.output if o.name == "maps"][0]

    # Substitui as saídas oficiais
    del graph.output[:]
    graph.output.extend([output_probs, output_maps])

    # 2. Injeta Metadados Padronizados RNDS
    metadata = {
        "model_name": "LuAna-EdgeAI-DenseNet169",
        "version": "2.0.0",
        "description": "Classificador e mapa atencional para 9 patologias torácicas e triagem de Tuberculose ativa com PCAM",
        "modality": "CR,DX",
        "body_part": "CHEST",
        "dimensionality": "2D",
        "preferred_ep": "webgpu,webgl,wasm",
        "input_tensor_name": "input",
        "input_shape": "1,3,512,512",
        "input_normalization": "(pixel - 128.0) / 64.0",
        "output_probabilities_name": "clinical_probabilities",
        "output_maps_name": "maps",
        "classes": "Atelectasia,Cardiomegalia,Alargamento Mediastino,Consolidação,Edema Pulmonar,Pneumotórax,Opacidade Pulmonar,Lesão Pulmonar,Derrame Pleural,Tuberculose (Escore Composto)",
        "radlex_codes": "RID28493,RID5791,RID28530,RID43255,RID4866,RID5352,RID28530,RID38780,RID34539,RID39500",
        "loinc_codes": "18748-4",
        "thresholds": "0.42,0.48,0.45,0.46,0.44,0.35,0.45,0.40,0.42,0.40",
        "snomed_ct_codes": "49436004,8186001,2717009,40974000,195662009,36118008,278500003,300958000,60046008,56717001",
        "institution": "Hospital Israelita Albert Einstein - Proadi-SUS",
        "project": "Banco de Imagens e Algoritmos RNDS (2027-2029)"
    }

    del model.metadata_props[:]
    for k, v in metadata.items():
        entry = model.metadata_props.add()
        entry.key = k
        entry.value = v

    onnx.checker.check_model(model)
    onnx.save(model, OUT_TORAX_ONNX)
    size_mb = os.path.getsize(OUT_TORAX_ONNX) / (1024 * 1024)
    print(f"    [OK] Salvo em: {OUT_TORAX_ONNX} ({size_mb:.2f} MB)")
    print(f"    [OK] Metadados injetados: {len(metadata)} tags clínicas e técnicas.")


def build_self_contained_neuro():
    print(f"\n[+] Processando Modelo Neuro (DeepCTE3D Crânio)...")
    print(f"    Origem: {NEURO_SRC_ONNX}")
    if not os.path.exists(NEURO_SRC_ONNX):
        raise FileNotFoundError(f"Modelo Neuro base não encontrado: {NEURO_SRC_ONNX}")

    model = onnx.load(NEURO_SRC_ONNX)

    metadata = {
        "model_name": "Neuro-CTE3D-BrainVentricles",
        "version": "1.2.0",
        "description": "Segmentação volumétrica tridimensional 3D U-Net de cérebro e ventrículos para tomografia computadorizada de crânio",
        "modality": "CT",
        "body_part": "HEAD",
        "dimensionality": "3D",
        "preferred_ep": "wasm",  # Obrigatório para Conv3D em navegador
        "input_tensor_name": "input_1",
        "input_shape": "1,256,256,256,1",
        "hu_window": "width=80,center=40",
        "output_tensor_name": "activation_26",
        "classes": "Parênquima Cerebral,Sistema Ventricular,Fundo/Estruturas Ósseas",
        "radlex_codes": "RID11281,RID10363,RID39556",
        "segmentation_thresholds": "0.35,0.45,0.50",
        "metric_definitions": "brain_volume_cm3,ventricle_volume_cm3,vic_ratio_percent",
        "institution": "Hospital Israelita Albert Einstein - Proadi-SUS",
        "project": "Banco de Imagens e Algoritmos RNDS (2027-2029)"
    }

    del model.metadata_props[:]
    for k, v in metadata.items():
        entry = model.metadata_props.add()
        entry.key = k
        entry.value = v

    onnx.checker.check_model(model)
    onnx.save(model, OUT_NEURO_ONNX)
    size_mb = os.path.getsize(OUT_NEURO_ONNX) / (1024 * 1024)
    print(f"    [OK] Salvo em: {OUT_NEURO_ONNX} ({size_mb:.2f} MB)")
    print(f"    [OK] Metadados injetados: {len(metadata)} tags clínicas e técnicas.")


def main():
    print("=" * 70)
    print(" Self-Contained ONNX Exporter — Zero-Egress Browser Runtime")
    print("=" * 70)
    build_self_contained_torax()
    build_self_contained_neuro()
    print("\n[SUCCESS] Modelos gerados e validados com êxito!")


if __name__ == "__main__":
    main()
