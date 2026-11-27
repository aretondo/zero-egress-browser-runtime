/**
 * FhirRndsBuilder - Construtor Oficial de Recursos HL7 FHIR R4 para a RNDS
 * Implements HL7 FHIR R4 Technical Result Bundle Models 1 & 2 (Offline Local Serialization):
 * 
 * - Modelo 1: Registro de Imagem (ImagingStudy + DiagnosticReport + Endpoint)
 * - Modelo 2: Resultado de IA (Observation + Device + Provenance)
 */

class FhirRndsBuilder {
  constructor(options = {}) {
    this.cnes = options.cnes || 'LOCAL-SANDBOX'; // Placeholder local sandbox identifier
    this.patientCns = options.patientCns || '700000000000001';
    this.patientName = options.patientName || 'Paciente SUS Demonstração';
  }

  /**
   * Constrói o Modelo 1: Registro de Imagem e Laudo Estruturado
   */
  buildModel1ImagingStudy(examData) {
    const studyId = `study-${examData.id || Date.now()}`;
    const reportId = `report-${examData.id || Date.now()}`;
    const endpointId = `endpoint-pacs-local`;

    let modalityCode = 'CR';
    let modalityDisplay = 'Computed Radiography';
    let bodySiteCode = 'RID1243';
    let bodySiteDisplay = 'Thorax';
    let loincReportCode = '18748-4';
    let loincReportDisplay = 'Diagnostic imaging study';

    if (examData.modality === 'CT') {
      modalityCode = 'CT';
      modalityDisplay = 'Computed Tomography';
      bodySiteCode = 'RID10363';
      bodySiteDisplay = 'Head';
      loincReportCode = '24725-4';
      loincReportDisplay = 'CT Head';
    } else if (examData.subtype === 'DERMOSCOPY' || examData.modality === 'DMS') {
      modalityCode = 'XC';
      modalityDisplay = 'Digital Dermoscopy (Epiluminescence)';
      bodySiteCode = 'RID38870';
      bodySiteDisplay = 'Skin';
      loincReportCode = '95655-7';
      loincReportDisplay = 'Dermoscopy digital image analysis';
    } else if (examData.modality === 'XC' || examData.bodyPart === 'SKIN') {
      modalityCode = 'XC';
      modalityDisplay = 'Clinical Photography (Smartphone Macro)';
      bodySiteCode = 'RID38870';
      bodySiteDisplay = 'Skin';
      loincReportCode = '95655-7';
      loincReportDisplay = 'Skin lesion digital macro photography analysis';
    }

    const bundle = {
      resourceType: "Bundle",
      id: `bundle-m1-${Date.now()}`,
      type: "transaction",
      timestamp: new Date().toISOString(),
      meta: {
        profile: ["http://rnds.saude.gov.br/fhir/r4/StructureDefinition/BRRegistroImagem-1.0"]
      },
      entry: [
        {
          fullUrl: `urn:uuid:${endpointId}`,
          resource: {
            resourceType: "Endpoint",
            id: endpointId,
            status: "active",
            connectionType: {
              system: "http://terminology.hl7.org/CodeSystem/endpoint-connection-type",
              code: "dicom-wado-rs",
              display: "DICOM WADO-RS"
            },
            name: "PACS Local do Estabelecimento (Acesso sob demanda)",
            address: `https://pacs.estabelecimento.saude.gov.br/wado-rs/studies/${studyId}`
          },
          request: { method: "POST", url: "Endpoint" }
        },
        {
          fullUrl: `urn:uuid:${studyId}`,
          resource: {
            resourceType: "ImagingStudy",
            id: studyId,
            status: "available",
            subject: {
              identifier: {
                system: "http://rnds.saude.gov.br/fhir/cns",
                value: this.patientCns
              },
              display: this.patientName
            },
            started: new Date().toISOString(),
            modality: [
              {
                system: "http://dicom.nema.org/resources/ontology/DCM",
                code: modalityCode,
                display: modalityDisplay
              }
            ],
            endpoint: [{ reference: `urn:uuid:${endpointId}` }],
            numberOfSeries: examData.numberOfSeries || 1,
            numberOfInstances: examData.numberOfInstances || 1,
            description: `Exame de ${modalityDisplay} - ${bodySiteDisplay}`
          },
          request: { method: "POST", url: "ImagingStudy" }
        },
        {
          fullUrl: `urn:uuid:${reportId}`,
          resource: {
            resourceType: "DiagnosticReport",
            id: reportId,
            status: "final",
            code: {
              coding: [
                {
                  system: "http://loinc.org",
                  code: loincReportCode,
                  display: loincReportDisplay
                }
              ]
            },
            subject: {
              identifier: {
                system: "http://rnds.saude.gov.br/fhir/cns",
                value: this.patientCns
              }
            },
            imagingStudy: [{ reference: `urn:uuid:${studyId}` }],
            conclusion: examData.clinicalConclusion || "Estudo radiológico realizado sem intercorrências.",
            issued: new Date().toISOString()
          },
          request: { method: "POST", url: "DiagnosticReport" }
        }
      ]
    };

    return bundle;
  }

  /**
   * Constrói o Modelo 2: Resultado de IA na Borda (Observation + Device + Provenance)
   */
  buildModel2AiObservation(inferenceResult, examData, engineMetadata, telemetry) {
    const deviceId = `device-${Date.now()}`;
    const obsId = `obs-ai-${Date.now()}`;
    const provId = `prov-${Date.now()}`;

    // 1. Recurso Device (Rastreabilidade do Algoritmo e Hash do Modelo)
    const deviceResource = {
      resourceType: "Device",
      id: deviceId,
      status: "active",
      deviceName: [
        {
          name: engineMetadata.model_name || "Einstein Edge AI Inferencer",
          type: "user-friendly-name"
        }
      ],
      version: [
        {
          value: engineMetadata.version || "2.0.0"
        }
      ],
      property: [
        {
          type: { text: "dimensionality" },
          valueString: engineMetadata.dimensionality || "2D"
        },
        {
          type: { text: "hardware_accelerator" },
          valueString: telemetry.provider || "WASM"
        },
        {
          type: { text: "inference_latency_ms" },
          valueInteger: telemetry.inferenceMs || 0
        },
        {
          type: { text: "total_latency_ms" },
          valueInteger: telemetry.totalMs || 0
        },
        {
          type: { text: "capture_modality" },
          valueString: (examData.subtype === 'DERMOSCOPY' || examData.modality === 'DMS') ? "Digital Dermoscopy (Epiluminescence 20x)" : (examData.bodyPart === 'SKIN' ? "Clinical Smartphone Macro Photography" : (examData.modality === 'CT' ? "Computed Tomography 3D" : "Chest Radiography 2D"))
        },
        {
          type: { text: "execution_environment" },
          valueString: "In-Browser Client (Edge AI - Zero Egress)"
        }
      ]
    };

    // 2. Componentes da Observação
    const components = [];

    if (inferenceResult.type === '2D_SKIN_LESION_CLASSIFICATION') {
      // Casos de Dermatologia / Melanoma (4 Classes PROADI-SUS)
      for (const f of inferenceResult.findings) {
        components.push({
          code: {
            coding: [
              {
                system: "http://radlex.org",
                code: f.radlexCode,
                display: f.name
              },
              {
                system: "http://snomed.info/sct",
                code: f.isMelanoma ? "2092003" : (f.isCarcinoma ? "254701007" : (f.isPreMalignant ? "400010006" : "102957003")),
                display: f.name
              }
            ]
          },
          valueQuantity: {
            value: f.probability,
            unit: "probability",
            system: "http://unitsofmeasure.org",
            code: "1"
          },
          interpretation: [
            {
              coding: [
                {
                  system: "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                  code: f.detected ? "POS" : "NEG",
                  display: f.detected ? "Alteração Presente / Suspeita" : "Dentro do Limiar Esperado"
                }
              ]
            }
          ]
        });
      }
    } else if (inferenceResult.type === '2D_CLASSIFICATION_HEATMAP') {
      // Casos de Tórax (9 patologias + Escore TB)
      for (const f of inferenceResult.findings) {
        components.push({
          code: {
            coding: [
              {
                system: "http://radlex.org",
                code: f.radlexCode,
                display: f.name
              }
            ]
          },
          valueQuantity: {
            value: f.probability,
            unit: f.isTbScore ? "score" : "probability",
            system: "http://unitsofmeasure.org",
            code: "1"
          },
          interpretation: [
            {
              coding: [
                {
                  system: "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                  code: f.detected ? "POS" : "NEG",
                  display: f.detected ? "Alteração Presente" : "Normal / Não Detectado"
                }
              ]
            }
          ]
        });
      }
    } else if (inferenceResult.type === '3D_VOLUMETRY_SEGMENTATION') {
      // Casos de Crânio (Volumetria)
      components.push(
        {
          code: {
            coding: [{ system: "http://radlex.org", code: "RID11281", display: "Brain Parenchyma Volume" }]
          },
          valueQuantity: {
            value: inferenceResult.brainVolumeCm3,
            unit: "cm3",
            system: "http://unitsofmeasure.org",
            code: "cm3"
          }
        },
        {
          code: {
            coding: [{ system: "http://radlex.org", code: "RID10363", display: "Ventricular System Volume" }]
          },
          valueQuantity: {
            value: inferenceResult.ventricleVolumeCm3,
            unit: "cm3",
            system: "http://unitsofmeasure.org",
            code: "cm3"
          }
        },
        {
          code: {
            coding: [{ system: "http://radlex.org", code: "RID39556", display: "Ventricle to Brain Ratio (VIC%)" }]
          },
          valueQuantity: {
            value: inferenceResult.vicPercent,
            unit: "%",
            system: "http://unitsofmeasure.org",
            code: "%"
          },
          interpretation: [
            {
              coding: [
                {
                  code: inferenceResult.vicPercent > 3.5 ? "H" : "N",
                  display: inferenceResult.vicPercent > 3.5 ? "Alargamento Ventricular" : "Fisiológico"
                }
              ]
            }
          ]
        }
      );

      if (inferenceResult.biomarkers && inferenceResult.biomarkers.evans) {
        const ev = inferenceResult.biomarkers.evans;
        components.push({
          code: {
            coding: [{ system: "http://loinc.org", code: "LP-DEEPCTE3D-EVANS", display: "Automatic 3D Evans Index" }]
          },
          valueQuantity: {
            value: ev.index,
            unit: "ratio",
            system: "http://unitsofmeasure.org",
            code: "1"
          },
          interpretation: [
            {
              coding: [{
                code: ev.isVentriculomegaly ? "H" : "N",
                display: ev.isVentriculomegaly ? "Ventriculomegalia (Evans > 0.30)" : "Normal (<= 0.30)"
              }]
            }
          ]
        });
      }

      if (inferenceResult.biomarkers && inferenceResult.biomarkers.asymmetry) {
        const asym = inferenceResult.biomarkers.asymmetry;
        components.push({
          code: {
            coding: [{ system: "http://loinc.org", code: "LP-DEEPCTE3D-ASYM", display: "Ventricular Hemisphere Asymmetry (D vs E)" }]
          },
          valueQuantity: {
            value: asym.asymmetryPct,
            unit: "%",
            system: "http://unitsofmeasure.org",
            code: "%"
          },
          interpretation: [
            {
              coding: [{
                code: asym.isSignificant ? "HH" : "N",
                display: asym.isSignificant ? `Assimetria Significativa (${asym.dominantSide})` : asym.dominantSide
              }]
            }
          ]
        });
      }

      if (inferenceResult.clinicalCdss) {
        const cdss = inferenceResult.clinicalCdss;
        components.push(
          {
            code: {
              coding: [{ system: "http://loinc.org", code: "LP-DEEPCTE3D-PCT-BRAIN", display: "Brain Normative Percentile (Silva et al. 2025)" }]
            },
            valueQuantity: { value: cdss.brainPercentile, unit: "%", system: "http://unitsofmeasure.org", code: "%" }
          },
          {
            code: {
              coding: [{ system: "http://loinc.org", code: "LP-DEEPCTE3D-PCT-VENTR", display: "Ventricular Normative Percentile (Silva et al. 2025)" }]
            },
            valueQuantity: { value: cdss.ventriclePercentile, unit: "%", system: "http://unitsofmeasure.org", code: "%" }
          },
          {
            code: {
              coding: [{ system: "http://rnds.saude.gov.br/fhir/CodeSystem/cdss-impression", code: cdss.category, display: cdss.title }]
            },
            valueString: cdss.preReportText
          }
        );

        if (cdss.longitudinal) {
          components.push({
            code: {
              coding: [{ system: "http://loinc.org", code: "LP-DEEPCTE3D-DELTA-VENTR", display: "Longitudinal Ventricular Volume Change (DVP/DVE)" }]
            },
            valueQuantity: {
              value: cdss.longitudinal.deltaVentrPct,
              unit: "%",
              system: "http://unitsofmeasure.org",
              code: "%"
            }
          });
        }
      }
    }

    // 3. Recurso Observation
    const observationResource = {
      resourceType: "Observation",
      id: obsId,
      status: "final",
      category: [
        {
          coding: [
            {
              system: "http://terminology.hl7.org/CodeSystem/observation-category",
              code: "imaging",
              display: "Imaging"
            }
          ]
        }
      ],
      code: {
        coding: [
          {
            system: "http://loinc.org",
            code: engineMetadata.loinc_codes || "18748-4",
            display: "Diagnostic imaging study / AI Interpretation"
          }
        ]
      },
      subject: {
        identifier: {
          system: "http://rnds.saude.gov.br/fhir/cns",
          value: this.patientCns
        },
        display: this.patientName
      },
      effectiveDateTime: new Date().toISOString(),
      device: {
        reference: `urn:uuid:${deviceId}`,
        display: engineMetadata.model_name || "Edge AI Model"
      },
      component: components
    };

    // 4. Recurso Provenance (Conformidade, Autoria e CNES)
    const provenanceResource = {
      resourceType: "Provenance",
      id: provId,
      target: [{ reference: `urn:uuid:${obsId}` }],
      recorded: new Date().toISOString(),
      agent: [
        {
          type: {
            coding: [
              {
                system: "http://terminology.hl7.org/CodeSystem/provenance-participant-type",
                code: "assembler",
                display: "Assembly Software"
              }
            ]
          },
          who: { reference: `urn:uuid:${deviceId}` }
        },
        {
          type: {
            coding: [
              {
                system: "http://terminology.hl7.org/CodeSystem/provenance-participant-type",
                code: "custodian",
                display: "Custodian Organization"
              }
            ]
          },
          who: {
            identifier: {
              system: "http://rnds.saude.gov.br/fhir/cnes",
              value: this.cnes
            },
            display: `Estabelecimento de Saúde CNES ${this.cnes}`
          }
        }
      ]
    };

    // Monta o Bundle de Transação RNDS Modelo 2
    return {
      resourceType: "Bundle",
      id: `bundle-m2-${Date.now()}`,
      type: "transaction",
      timestamp: new Date().toISOString(),
      meta: {
        profile: ["http://rnds.saude.gov.br/fhir/r4/StructureDefinition/BRResultadoIA-1.0"]
      },
      entry: [
        {
          fullUrl: `urn:uuid:${deviceId}`,
          resource: deviceResource,
          request: { method: "POST", url: "Device" }
        },
        {
          fullUrl: `urn:uuid:${obsId}`,
          resource: observationResource,
          request: { method: "POST", url: "Observation" }
        },
        {
          fullUrl: `urn:uuid:${provId}`,
          resource: provenanceResource,
          request: { method: "POST", url: "Provenance" }
        }
      ]
    };
  }
}

window.FhirRndsBuilder = FhirRndsBuilder;
