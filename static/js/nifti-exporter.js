/**
 * NiftiExporter - Gerador Binário NIfTI-1 (.nii) 100% Client-Side
 * Hospital Israelita Albert Einstein • Proadi-SUS Imaging Bank
 * 
 * Empacota as máscaras volumétricas 256x256x256 editadas no navegador em arquivo .nii padrão
 * compatível com 3D Slicer Desktop, ITK-SNAP, SimpleITK, NiBabel e MONAI:
 * - Label 0: Fundo
 * - Label 1: Parênquima Encefálico
 * - Label 2: Sistema Ventricular
 * - Label 3: Lesão / ROI Manual
 */

class NiftiExporter {
  static buildSegmentationNiftiBuffer({
    brainMask,
    ventricleMask,
    roiMask,
    extraSegments = [],
    size = 256,
    voxelSpacing = [1.0, 1.0, 1.0]
  }) {
    const headerSize = 352;
    const totalVoxels = size * size * size;
    const buffer = new ArrayBuffer(headerSize + totalVoxels);
    const view = new DataView(buffer);
    const bytes = new Uint8Array(buffer);

    // 1. Cabeçalho oficial NIfTI-1 (348 bytes + 4 bytes vox_offset padding = 352 bytes, Little Endian)
    view.setInt32(0, 348, true); // sizeof_hdr = 348

    // dim[0..7]: 3 dimensões (size x size x size)
    view.setInt16(40, 3, true);
    view.setInt16(42, size, true);
    view.setInt16(44, size, true);
    view.setInt16(46, size, true);
    view.setInt16(48, 1, true);
    view.setInt16(50, 1, true);
    view.setInt16(52, 1, true);
    view.setInt16(54, 1, true);

    // datatype = 2 (DT_UINT8), bitpix = 8
    view.setInt16(70, 2, true);
    view.setInt16(72, 8, true);

    // pixdim[0..3]: espaçamento físico em mm
    view.setFloat32(76, 1.0, true);
    view.setFloat32(80, voxelSpacing[0] || 1.0, true);
    view.setFloat32(84, voxelSpacing[1] || 1.0, true);
    view.setFloat32(88, voxelSpacing[2] || 1.0, true);

    // vox_offset = 352.0
    view.setFloat32(108, 352.0, true);
    // scl_slope = 1.0, scl_inter = 0.0
    view.setFloat32(112, 1.0, true);
    view.setFloat32(116, 0.0, true);

    // xyzt_units = 2 (mm)
    view.setUint8(123, 2);

    // qform_code = 1, sform_code = 1 (orientação anatômica básica)
    view.setInt16(252, 1, true);
    view.setInt16(254, 1, true);
    view.setFloat32(280, -(voxelSpacing[0] || 1.0), true); // srow_x
    view.setFloat32(300, -(voxelSpacing[1] || 1.0), true); // srow_y
    view.setFloat32(320, voxelSpacing[2] || 1.0, true);    // srow_z

    // descrip (80 bytes no offset 148)
    const descrip = 'Einstein 3D Slicer Web Studio (Client-Side Edge AI)';
    for (let i = 0; i < Math.min(descrip.length, 79); i++) {
      bytes[148 + i] = descrip.charCodeAt(i);
    }

    // magic = "n+1\0" no offset 344
    bytes[344] = 0x6e; // 'n'
    bytes[345] = 0x2b; // '+'
    bytes[346] = 0x31; // '1'
    bytes[347] = 0x00; // '\0'

    // 2. Consolida labels no payload uint8 (base: Parênquima 1, Ventrículos 2, ROI 3, seguidos pelos customizados >= 4)
    const payloadOffset = headerSize;
    for (let i = 0; i < totalVoxels; i++) {
      if (roiMask && roiMask[i]) {
        bytes[payloadOffset + i] = 3;
      } else if (ventricleMask && ventricleMask[i]) {
        bytes[payloadOffset + i] = 2;
      } else if (brainMask && brainMask[i]) {
        bytes[payloadOffset + i] = 1;
      }
    }

    if (Array.isArray(extraSegments) && extraSegments.length > 0) {
      for (const seg of extraSegments) {
        if (!seg || !seg.mask) continue;
        const labelVal = Math.max(4, Math.min(255, Number(seg.id) | 0));
        const mask = seg.mask;
        for (let i = 0; i < totalVoxels; i++) {
          if (mask[i]) {
            bytes[payloadOffset + i] = labelVal;
          }
        }
      }
    }

    return buffer;
  }

  static exportSegmentationNifti({
    brainMask,
    ventricleMask,
    roiMask,
    extraSegments = [],
    size = 256,
    voxelSpacing = [1.0, 1.0, 1.0],
    filename = 'segmentacao_slicer_web.nii'
  }) {
    const buffer = NiftiExporter.buildSegmentationNiftiBuffer({
      brainMask,
      ventricleMask,
      roiMask,
      extraSegments,
      size,
      voxelSpacing
    });

    // 3. Dispara download direto no navegador (Zero Servidor)
    const blob = new Blob([buffer], { type: 'application/octet-stream' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => {
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    }, 1000);

    return {
      filename,
      bytesTotal: buffer.byteLength
    };
  }
}

if (typeof window !== 'undefined') window.NiftiExporter = NiftiExporter;
if (typeof module !== 'undefined' && module.exports) module.exports = NiftiExporter;
