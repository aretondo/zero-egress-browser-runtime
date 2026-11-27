# Open-Access Sample & Cohort-30 Datasets

No institutional patient data are included in this repository. Only open-access public samples are referenced:

- **Included lightweight 2D open-access samples:**
  - `MCUCXR_0001_0.png` — U.S. National Library of Medicine (NLM) Montgomery County Chest X-ray Set (**Public Domain**).
  - `ISIC_0024211.jpg` — International Skin Imaging Collaboration (ISIC) Archive (**CC-0**).
- **Full Cohort-30 manifest (`static/cohort30-manifest.json`):**
  - **10 Chest X-rays:** NLM Montgomery County CXR Set (Public Domain) — place PNGs in `static/example_exams/cohort30/cxr/`.
  - **10 Dermatological Photos:** ISIC Archive (CC-0) — place JPGs in `static/example_exams/cohort30/skin/`.
  - **10 Non-Contrast Head CTs:** The Cancer Imaging Archive (TCIA: `Anti-PD-1_Lung`, `CMB-CRC`, `CMB-MEL`, `CPTAC-AML`, `CPTAC-CM`; CC BY 3.0/4.0, see `TCIA_LICENSE.txt`) — place DICOM series under `example_exams/TC_Cranio/Series_TCIA_Cohort30_01/` .. `Series_TCIA_Cohort30_10/` and `example_exams/TC_Cranio/Series_TCIA_AntiPD1_HeadCT_42f/`.
