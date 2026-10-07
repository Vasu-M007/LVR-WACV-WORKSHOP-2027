# WACV 2027 LVR submission compliance review

Checked on 7 October 2026. User-facing times below are IST (Asia/Kolkata).

**Verdict: do not submit the current files unchanged.** The main manuscript largely meets the archival review format. Its definite formatting omission is the placeholder submission ID. The supplement contains a passage that conflicts with the linked supplementary-material policy, and several tables need layout repairs. The workshop's public submission configuration also leaves the supplementary upload workflow unclear.

Reviewed files: [main.pdf](../../paper/main.pdf), [supplementary.pdf](../../paper/supplementary.pdf), both complete manuscript sources, their included tables, teaser source, bibliography, template and build logs. I inspected all 26 rendered PDF pages, compared the template with a freshly downloaded official kit, rebuilt both documents in an isolated temporary directory, and ran the repository's current numerical consistency checker. I did not alter the manuscript, PDFs, experiment code or results.

## Applicable requirements and submission route

This manuscript fits the workshop's **archival regular-paper category**. The workshop offers 8-page archival papers, 4-page non-archival short papers and presentation-only submissions. It explicitly links the WACV 2027 kit and author guidelines. Its scope includes causal interventions, interpretability and failure analysis of visual reasoning, which match the manuscript's controlled updates and retrieval interventions. [Official LVR call](https://chenliu-1996.github.io/LVR-WACV2027/).

Use the [LVR workshop OpenReview group](https://openreview.net/group?id=thecvf.com/WACV/2027/Workshop/LVR), rather than the main conference's round-one or round-two groups. The main conference's June/August submission deadlines do not replace the workshop deadline.

## Findings requiring action

### 1. Replace the paper-ID placeholder in both documents

- Main source: `paper/main.tex:20`.
- Supplement source: `paper/supplementary.tex:16`.
- Current value: `\def\wacvPaperID{*****}`.
- Both PDFs visibly print `Paper ID *****` and `#*****` in review markings.

The kit requires the submission-system paper ID in the review PDF. Obtain the workshop submission number, put the same number in both sources and rebuild. This is the clearest reason the existing main PDF is not ready unchanged. [Official author kit](https://wacv.thecvf.com/static/wacv-2027-author-kit-template.zip).

### 2. Remove or incorporate the supplement-only COCO result

Supplement S8, page 10, `paper/supplementary.tex:713`, reports that swaps of objects in COCO photographs reproduced stale answers. The main manuscript discusses Imagenette photographs and never introduces COCO. The linked guidelines prohibit supplementary results on additional datasets. Labelling this result an unused pilot does not provide an explicit policy exemption. [WACV author guidelines, supplementary material](https://wacv.thecvf.com/Conferences/2027/AuthorGuides).

The smallest repair is to remove the COCO result assertion from the submitted supplement while retaining internal records. Alternatively, introduce the COCO experiment and its result adequately in the main paper within eight pages. The supplement-only LVR-7B latent-loop pilot in the same paragraph also merits an editorial decision: either make its relationship to the main paper explicit or omit its numerical results from the submission. A new model on existing grid stimuli is not, by itself, the same clear additional-dataset violation as COCO.

This finding concerns the **supplement**, not the main PDF by itself. I found no published workshop exception to the linked policy.

### 3. Repair the supplementary table layout

These are visible presentation problems, with corroborating build warnings:

| Location | Finding | Suggested repair |
|---|---|---|
| Supplement page 11, Table S2 | The registration table and caption exceed the text height; the caption reaches the page-number area. LaTeX reports a float 39.7449 points too tall. | Split the table across pages, use a multipage table, or put this material in a suitable single-column layout. |
| Supplement page 14, Table S5 | Table extends beyond the normal right text boundary. The build reports a 13.90572-point overfull box. | Reflow headings or give the table an appropriate width. |
| Supplement page 15, Table S8 | Another table exceeds its width; build reports a 17.28835-point overfull box. | Reflow or resize while preserving readable text. |
| Supplement page 14, Table S7 | Numerical text is approximately 4–5 points after scaling. | Use a full-width table or split its columns. |

Supplementary PDFs have flexible formatting, so these are legibility and layout defects, not evidence that the main paper exceeds its page limit. [WACV supplementary-format FAQ](https://wacv.thecvf.com/Conferences/2027/AuthorGuides).

### 4. Enlarge the main paper's Table 2

Table 2 on main PDF page 7 scales a wide table into one column (`paper/main.tex:367`). Its table text is approximately 5 points and difficult to read at normal printed size. Make it full-width, reduce the columns, or retain a compact summary here and the full table in the supplement. Some teaser annotations are approximately 4–6 points and should also be enlarged where they convey essential information.

The kit asks that graphics remain readable in a printed paper. I classify this as a formatting/legibility concern; I cannot establish an automatic-rejection rule for a particular table font size. The 10-point body font itself is not reduced. [Official author kit](https://wacv.thecvf.com/static/wacv-2027-author-kit-template.zip).

## Checks that passed

| Check | Evidence |
|---|---|
| Main-paper length | 10 PDF pages total. The conclusion ends on page 8; references begin on page 8. Pages 9–10 contain references only. |
| Reference-page allowance | The kit permits additional reference pages; the total of 10 pages is therefore acceptable for the archival category. |
| Official template | Local `wacv.sty` and `ieeenat_fullname.bst` are byte-for-byte identical to the current official 2027 download. |
| Review mode | `review,algorithms` is enabled; anonymous author block, red review rulers and page numbers are present. “Algorithms Track” is a template setting, not the workshop's archival/non-archival category. |
| Page geometry | Both PDFs use US Letter, 612 × 792 points; standard two-column manuscript body and unchanged template geometry. |
| Main typography | Standard Times-family body; normal template caption and reference styling. Tiny table/figure text is addressed above. |
| Fonts | All listed fonts are embedded; no Type 3 fonts were found. |
| Anonymity | No author names, affiliations, acknowledgments or identifying project links found in manuscript prose. PDF Author, Title, Subject and Keywords metadata are empty. Bibliographic author names and the public Imagenette link are ordinary citations. |
| PDF properties | Both are PDF 1.5, unencrypted, with no JavaScript or forms. |
| File size | Main: 623,751 bytes; supplement: 595,699 bytes. |
| Abstract | Source abstract: 1,384 characters, approximately 222 words; comfortably within the public form's character limit. |
| References/cross-references | No unresolved `??` references or undefined-citation warnings in the supplied PDFs/logs. |
| Build | Both main and supplement compile successfully with pdfLaTeX/BibTeX. Rebuilt text matches supplied text; main differences are review-ruler labels only. |
| Numerical consistency | Current `paper/verify_paper.py` exits successfully: **861/861 checks pass** — 639 raw-row, 143 saved-summary, 7 local-array, 44 report-string and 28 manuscript-text checks. |

These numerical checks establish consistency with local records, not independent replication of model experiments or exhaustive verification of every inference. No fresh GPU experiments were run.

The manuscript already states task/model limitations, NF4 quantization, internal rather than external registration, failed tests, exploratory analyses, and the limits of its causal interpretation. I found no compliance requirement that necessitates new experiments. Its workshop fit is good; compliance does not determine acceptance.

## Bibliography correction recommended

All 46 arXiv IDs in `refs.bib` resolve in the live arXiv API; 41 of those entries are actually cited across the submitted documents. The main bibliography contains 45 references. Non-arXiv checks also confirmed the Wong paper's ACL record and Kahneman paper's publisher record.

Reference [29], `osaka2026vab` (`paper/refs.bib:283`), uses **Visual Access Boundaries in Vision-Language Model Reasoning**. That is a valid [v1 title](https://arxiv.org/abs/2607.12815v1), not a nonexistent paper. The [current v3](https://arxiv.org/abs/2607.12815) is titled **What Keeps Vision-Language Models Looking at the Image?** and revises the framing. Either explicitly cite `arXiv:2607.12815v1`, matching the historical claim discussed in the manuscript, or update the title and related-work summary to v3. This is a bibliographic/version clarification, not a demonstrated fabricated citation.

## Deadline and portal configuration

**Submit before 11 October 2026, 4:30 p.m. IST, preferably substantially earlier.** Two official sources disagree:

| Source | Recorded deadline | IST conversion |
|---|---|---|
| Workshop website countdown | 10 October 2026, 23:59:59 AoE (UTC−12) | 11 October, 17:29:59 IST |
| Public OpenReview submission invitation | `duedate = 1791716400000`, 11 October, 11:00 UTC | **11 October, 16:30 IST** |
| OpenReview invitation expiration | `expdate = 1791718200000`, 11 October, 11:30 UTC | 11 October, 17:00 IST |

Use the earlier configured due time; expiration is not an extension. Sources: [workshop website](https://chenliu-1996.github.io/LVR-WACV2027/) and [public OpenReview invitation JSON](https://api2.openreview.net/invitations?id=thecvf.com%2FWACV%2F2027%2FWorkshop%2FLVR%2F-%2FSubmission).

The public invitation currently provides a main PDF field (50 MB), a 5,000-character abstract limit, authors, keywords, optional TL;DR and required consent fields. It does **not** expose a supplementary-file field or a submission-category selector. This does not prove that a logged-in submission has no separate later workflow. Confirm the upload procedure in your account or with the listed organizers before relying on the supplement being delivered. Do not append the supplement to the main PDF: non-reference content after page 8 would invalidate the checked page-limit structure.

## Items the repository cannot establish

- All authors' approved OpenReview profiles, correct author list and conflicts.
- Prior acceptance/publication or concurrent overlapping submissions; archival eligibility depends on the applicable dual-submission policy.
- Research-tool disclosures beyond the evaluated VLMs. If other LLM tools materially generated/filtered data, figures or experimental methodology, describe that use; writing assistance alone does not automatically imply a required disclosure.

These are checks for the authors, rather than defects established in the PDF. [WACV author guidelines](https://wacv.thecvf.com/Conferences/2027/AuthorGuides).

## Files examined

SHA-256 hashes pin this verdict to the supplied PDFs:

Saved evidence: [OpenReview form](compliance_evidence_2026_10_07/openreview_submission.json), [workshop configuration](compliance_evidence_2026_10_07/openreview_group.json), [verification output](compliance_evidence_2026_10_07/verify_paper.txt), and [live arXiv metadata](compliance_evidence_2026_10_07/arxiv_live.xml).

```text
main.pdf
f6d5a79fb410d6c3129ee5fdee74847292b042ec53a21c6acef7de9af7d10dc1

supplementary.pdf
80c8b47ae503a06d46305e66352b18c054c77b1e528f734936f1c62cf1bd2f6d
```

After correcting the ID, resolving supplement-only dataset results, improving table layout and verifying the upload workflow, rebuild and inspect the exact PDFs you will upload. This review covers the anonymous submission edition; accepted-paper production requirements are a later step.
