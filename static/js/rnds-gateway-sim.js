/**
 * RndsGatewaySim - Offline Local HL7 FHIR R4 Serialization & Receipt Simulator (100% Client-Side)
 * Zero-Egress Browser Runtime — Proadi-SUS Imaging Bank • Hospital Israelita Albert Einstein
 *
 * Executes strictly inside the browser sandbox (no external RNDS/PACS transmission):
 * 1. Structural validation of the HL7 FHIR R4 Bundle (Model 1 or Model 2).
 * 2. Local WebCrypto SHA-256 payload fingerprinting.
 * 3. Browser-local audit persistence in localStorage ('rnds_transactions').
 * 4. Offline simulation receipt for UI demonstration only.
 */

class RndsGatewaySim {
  static STORAGE_KEY = 'rnds_transactions';

  /**
   * Validates and fingerprints a local FHIR R4 Bundle (offline sandbox simulation).
   */
  static async transmit(payload) {
    const bundle = payload.bundle;

    if (!bundle || typeof bundle !== 'object' || bundle.resourceType !== 'Bundle') {
      throw new Error("Invalid payload: root resource must be an HL7 FHIR R4 'Bundle'.");
    }

    const entries = bundle.entry || [];
    if (entries.length === 0) {
      throw new Error("Empty Bundle: must contain at least one resource (Observation or ImagingStudy).");
    }

    const rawJson = JSON.stringify(bundle);
    const payloadSizeKb = parseFloat((new TextEncoder().encode(rawJson).length / 1024.0).toFixed(2));

    const imageBaselineMb = payload.modality === 'CT' ? 60.0 : 30.0;
    const cloudSavingsMb = parseFloat((imageBaselineMb - (payloadSizeKb / 1024.0)).toFixed(2));

    const now = new Date();
    const timestampStr = now.toISOString();
    const randomHex3 = Math.floor(Math.random() * 0xffffff).toString(16).padStart(6, '0').toUpperCase();
    const randomHex4 = Math.floor(Math.random() * 0xffffffff).toString(16).padStart(8, '0').toUpperCase();
    
    const ymd = now.toISOString().replace(/[-:T]/g, '').substring(0, 14);
    const txId = `LOCAL-FHIR-${ymd}-${randomHex3}`;
    const protocol = `LOCAL-SIM-${now.getFullYear()}-${randomHex4}`;

    // WebCrypto SHA-256 fingerprint computed locally in browser (offline simulation; no external CA)
    const cnes = payload.cnes || 'LOCAL-SANDBOX';
    const sigPayload = `${cnes}|${txId}|${timestampStr}|${rawJson}`;
    const hashBuffer = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(sigPayload));
    const hashArray = Array.from(new Uint8Array(hashBuffer));
    const digitalSignature = hashArray.map(b => b.toString(16).padStart(2, '0')).join('');

    const record = {
      transaction_id: txId,
      timestamp: timestampStr,
      modality: payload.modality || 'CT',
      body_part: payload.bodyPart || 'HEAD',
      model_name: payload.modelName || 'Neuro DeepCTE3D',
      model_version: payload.modelVersion || '1.2.0',
      patient_cns: payload.patientCns || '000000000000000',
      cnes: cnes,
      hardware_provider: payload.hardwareProvider || 'wasm',
      payload_size_kb: payloadSizeKb,
      cloud_savings_mb: cloudSavingsMb,
      status_code: 201,
      protocol_number: protocol,
      digital_signature: digitalSignature,
      raw_bundle_json: rawJson
    };

    this._saveRecord(record);

    return {
      status: "success",
      statusCode: 201,
      transactionId: txId,
      protocolNumber: protocol,
      timestamp: timestampStr,
      cnes: cnes,
      payloadSizeKb: payloadSizeKb,
      cloudSavingsMb: cloudSavingsMb,
      digitalSignature: digitalSignature,
      message: "HL7 FHIR R4 technical bundle validated and SHA-256 fingerprinted locally (offline simulation; zero external egress)."
    };
  }

  static _saveRecord(record) {
    try {
      const records = this.listTransactions(100);
      records.unshift(record);
      localStorage.setItem(this.STORAGE_KEY, JSON.stringify(records.slice(0, 100)));
    } catch (e) {
      console.warn('[RndsGatewaySim] Falha ao persistir em localStorage:', e);
    }
  }

  static listTransactions(limit = 50) {
    try {
      const raw = localStorage.getItem(this.STORAGE_KEY);
      if (!raw) return [];
      const list = JSON.parse(raw);
      return Array.isArray(list) ? list.slice(0, limit) : [];
    } catch (e) {
      return [];
    }
  }

  static getStats() {
    const list = this.listTransactions(1000);
    const count = list.length;
    let totalKb = 0;
    let totalMbSaved = 0;

    for (const r of list) {
      totalKb += r.payload_size_kb || 0;
      totalMbSaved += r.cloud_savings_mb || 0;
    }

    return {
      totalTransmissions: count,
      totalTrafficSentKb: parseFloat(totalKb.toFixed(2)),
      totalTrafficSavedMb: parseFloat(totalMbSaved.toFixed(2)),
      totalTrafficSavedGb: parseFloat((totalMbSaved / 1024.0).toFixed(3)),
      ratioReduction: totalKb > 0 ? parseFloat(((totalMbSaved * 1024.0) / totalKb).toFixed(1)) : 1000.0
    };
  }
}

window.RndsGatewaySim = RndsGatewaySim;
