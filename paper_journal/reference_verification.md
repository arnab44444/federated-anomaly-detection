# Reference verification summary

Search and verification date: **22 Nov 2026**. The metadata of every reference in `manuscript.docx` was checked against at least one authoritative source: Crossref DOI record, publisher page, PMLR / NeurIPS / USENIX / MLSys proceedings page, or arXiv abstract page. dblp, OpenReview, IEEE Xplore, ScienceDirect and ASCE blocked automated access, so Crossref was used for those records.

**Evidence levels**

- **M:** metadata verified.
- **A:** abstract inspected.
- **F:** full text, or a large part of it, inspected.
- **Peer-reviewed vs. preprint:** preprints are labelled "(preprint)" in the manuscript text.

The manuscript makes only those statements about a cited work that are supported at the evidence level listed.

| Key | Reference (short) | Status | Evidence | Notes |
|---|---|---|---|---|
| mcmahan2017 | McMahan et al., AISTATS 2017, PMLR 54:1273–1282 | peer-reviewed | M, A | |
| li2020fedprox | Li et al., MLSys 2020, 2:429–450 | peer-reviewed | M, A | The MLSys abstract reports 18.8%; that number is not used. |
| arivazhagan2019 | Arivazhagan et al., arXiv:1912.00818 | preprint | M, A | |
| collins2021 | Collins et al., ICML 2021, PMLR 139:2089–2099 | peer-reviewed | M, A | |
| zhao2025autofed | Zhao, Shang, Li, arXiv:2512.24625 | preprint | M, A, F (partly) | Node-dependent parameters are kept local for **shape** reasons, not privacy. The manuscript states this. |
| bonawitz2017 | Bonawitz et al., CCS 2017, pp. 1175–1191, doi 10.1145/3133956.3133982 | peer-reviewed | M, A | |
| zhu2019dlg | Zhu, Liu, Han, NeurIPS 2019 | peer-reviewed | M, A | NeurIPS page numbers are not published, so omitted. |
| geiping2020 | Geiping et al., NeurIPS 2020 | peer-reviewed | M, A | Page numbers omitted. |
| he2021stealing | He et al., USENIX Security 2021, pp. 2669–2686 | peer-reviewed | M, A | |
| fu2025 | Fu et al., CCS 2025, pp. 2144–2158, doi 10.1145/3719027.3765173 | peer-reviewed | M, A | A search-snippet claim ("100% TPL") was not verified and is **not used**. |
| nguyencong2026 | Nguyen-Cong, Hy, Dinh, arXiv:2604.21094 | preprint | M, A | |
| zari2024 | Zari et al., ACSAC 2024, doi 10.1109/ACSAC63791.2024.00068 | peer-reviewed | M, A | Page numbers not verified, so omitted. |
| yang2026popets | Yang et al., PoPETs 2026(2):157–179, doi 10.56553/popets-2026-0042 | peer-reviewed | M, A | Adversary role (client or server) not verified; the manuscript says only "through poisoning". |
| mcmahan2018dp | McMahan et al., ICLR 2018 | peer-reviewed | M, A | **Verified 24 Nov 2026:** listed as a main-conference poster in the ICLR 2018 schedule (iclr.cc/Conferences/2018/Schedule?type=Poster); arXiv 1710.06963 comment: "Camera-ready ICLR 2018 version". |
| blanchard2017 | Blanchard et al., NeurIPS 2017 | peer-reviewed | M, A | Page numbers omitted. |
| yin2018 | Yin et al., ICML 2018, PMLR 80:5650–5659 | peer-reviewed | M, A | **Verified 24 Nov 2026:** volume, pages and title on proceedings.mlr.press/v80/yin18a.html. The PMLR page swaps the third author's names ("Ramchandran Kannan"); arXiv 1803.01498 gives "Kannan Ramchandran" (given name Kannan), as cited. |
| baruch2019 | G. Baruch, M. Baruch, Y. Goldberg, NeurIPS 2019 | peer-reviewed | M, A | Author order verified: Gilad first. |
| stich2018 | Stich et al., NeurIPS 2018 | peer-reviewed | M, A | |
| li2021deepfed | Li et al., IEEE TII 17(8):5615–5624, doi 10.1109/TII.2020.3023430 | peer-reviewed | M, A | The dataset is not named in the abstract, and the manuscript says so. No numbers are quoted. |
| wang2026flstam | Wang et al., ADMA 2025, LNAI 16197:129–141 (Springer, ©2026), doi 10.1007/978-981-95-3453-1_9 | peer-reviewed | M, A | F1 97.86% on SWaT is quoted as reported. Its evaluation protocol is not stated in the abstract. |
| belay2026 | Belay, Rasheed, Salvo Rossi, arXiv:2601.01701 | preprint | M, A, F | The paper is internally inconsistent about its feature count; the manuscript does not use that number. |
| owusu2026 | Osei Owusu et al., J. Comput. Netw. Commun. 2026, Art. 7289868, doi 10.1155/jcnc/7289868 | peer-reviewed | M, A | Author given names verified via Crossref. |
| perales2026 | Perales Gómez et al., IEEE Access 14:64822–64835, doi 10.1109/ACCESS.2026.3681545 | peer-reviewed | M, A | |
| huang2024fedsmae | Huang, Xu, Yang, IEEE ICPS 2024, pp. 1–6, doi 10.1109/ICPS59941.2024.10640001 | peer-reviewed | M, A | No datasets are named in the abstract. |
| perdigao2024 | Perdigão et al., NOMS 2024, pp. 1–5, doi 10.1109/NOMS59830.2024.10574962 | peer-reviewed | M, A | Uses traffic data, not process time series. |
| tursucular2026 | Tursucular, Mohanty, Mohamed, Gebraeel, arXiv:2602.13485 | preprint | M, A, F | **Verified 24 Nov 2026** in the HTML full text, Table 3 ("RCA performance (AC@k) on real-world datasets"): HAI (23.05) AC@1 0.76, AC@2 0.94. AC@k ranks *clients* (sub-processes), not sensors; the manuscript now says so. |
| mohanty2026 | Mohanty, Ramanan, Gebraeel, arXiv:2602.21928 | preprint | M, A, F | HAI results sit in an appendix that was not visible, so no numbers are quoted. |
| deng2021gdn | Deng & Hooi, AAAI 2021, 35(5):4027–4035, doi 10.1609/aaai.v35i5.16523 | peer-reviewed | M, A, F, and official code | The code-level claim was verified in the official repository (commit 9853899). evaluate.py's get_err_scores uses test-set median and IQR, and main.py defaults to `-report best`, the test-label-tuned threshold. |
| zhao2020mtadgat | Zhao et al., ICDM 2020, pp. 841–850, doi 10.1109/ICDM50108.2020.00093 | peer-reviewed | M, A, F | |
| audibert2020usad | Audibert et al., KDD 2020, pp. 3395–3404, doi 10.1145/3394486.3403392 | peer-reviewed | M, A | USAD's numbers are not quoted. |
| tuli2022tranad | Tuli et al., PVLDB 15(6):1201–1214, doi 10.14778/3514061.3514067 | peer-reviewed | M, A | |
| xu2022anomalytransformer | Xu et al., ICLR 2022 | peer-reviewed | M, A, F | Uses point adjustment; the manuscript says so. |
| zheng2024cstgl | Zheng et al., IEEE TNNLS 35(9):11802–11816, doi 10.1109/TNNLS.2023.3325667 | peer-reviewed | M, A | |
| kim2022 | Kim et al., AAAI 2022, 36(7):7194–7201, doi 10.1609/aaai.v36i7.20680 | peer-reviewed | M, A | |
| wu2023flawed | Wu & Keogh, IEEE TKDE 35(3):2421–2429, 2023, doi 10.1109/TKDE.2021.3112126 | peer-reviewed | M, A | Cited as 2023, the final issue. |
| fung2022 | Fung et al., ESORICS 2022, LNCS, pp. 493–513, doi 10.1007/978-3-031-17143-7_24 | peer-reviewed | M, A | LNCS volume number not verified, so omitted. |
| lamberts2023sok | Lamberts et al., J. Syst. Res. 3(1), 2023, doi 10.5070/SR33162445 | peer-reviewed | M, A | |
| kus2022 | Kus et al., CPSS 2022, pp. 73–84, doi 10.1145/3494107.3522773 | peer-reviewed | M, A | |
| liu2008iforest | Liu, Ting, Zhou, ICDM 2008, pp. 413–422, doi 10.1109/ICDM.2008.17 | peer-reviewed | M, A | |
| shin2020hai | Shin et al., USENIX CSET 2020 | peer-reviewed workshop | M, A | Page numbers not verified, so omitted. |
| haigithub | HAI dataset repository, github.com/icsdataset/hai | dataset | M | The repository was used directly. The data files were SHA-256 verified. |
| taormina2018 | Taormina et al., J. Water Resour. Plann. Manage. 144(8):04018048, doi 10.1061/(ASCE)WR.1943-5452.0000969 | peer-reviewed | M, A | All 36 authors verified; the reference list gives "et al.". |
| goh2016swat | Goh et al., CRITIS 2016, LNCS 10242:88–99 (2017), doi 10.1007/978-3-319-71368-7_8 | peer-reviewed | M, A | |
| ferrag2022 | Ferrag et al., IEEE Access 10:40281–40306, doi 10.1109/ACCESS.2022.3165809 | peer-reviewed | M, A | |
| moustafa2021 | Moustafa, Sustain. Cities Soc. 72:102994, doi 10.1016/j.scs.2021.102994 | peer-reviewed | M, A | |
| galal2026 | Galal, arXiv:2608.15761 | preprint | M, A | |
| rieth2018 | Rieth et al., AHFE 2017, AISC 595:52–63 (©2018), doi 10.1007/978-3-319-60384-1_6 | peer-reviewed | M, A | |
| epytflow | EPyT-Flow BATADAL loader (attack timelines) | software | M | **Verified 24 Nov 2026** against the official competition site (www.batadal.net/data.html, attack tables for training dataset 2 and the test dataset): all 14 start/end hours match; the windows include both end points, as in our loader (`time <= end`). |

## Items that could not be fully verified

- **Missing page numbers:** NeurIPS and the HAI CSET paper have no published page numbers, and the ACSAC 2024 paper's page numbers were not verified. These are omitted.
- The four items flagged in the first version (ICLR 2018 record, Yin et al. author name, Tursucular et al. AC@1, BATADAL timelines) were verified on 24 Nov 2026; see the table.

## Rejected candidates

Not cited, because the abstract could not be inspected or the source was not peer-reviewed or verifiable:

- Huong et al., Computers in Industry 2021: abstract not accessible.
- Yang et al., *Information Fusion* 2026 review: metadata only.
- FedeX (IEEE Access 2022): not verified.
- Zhang et al., J. Supercomputing 2024: evaluation protocol unclear.
- ECNU-GNN: only the preprint abstract was seen.
