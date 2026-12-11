# Dataset provenance and label policy

## Download source and original collections

Our project uses six email collections with a total of 82,486 rows, obtained from the [Phishing Email Dataset on Kaggle](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset). The associated [research paper by Al-Subaiey et al.](https://www.sciencedirect.com/science/article/pii/S0045790624005524?via%3Dihub) links to this Kaggle dataset. The [Phishing Email Curated Datasets on Zenodo](https://doi.org/10.5281/zenodo.8339691) is referenced as the underlying curated collection. We have not verified that the Kaggle and Zenodo files are byte-for-byte identical. Zenodo and the original corpus documentation below are provenance references, not additional sources of training data.

| Dataset | Negative / positive labels | Original purpose and documentation |
|---|---:|--- |
| CEAS 2008 | 17,312 / 21,842 | [CEAS Spam Filter Challenge](https://ceas.cc/2008/challenge.html?redirect=true): spam filter evaluation. |
| Enron | 15,791 / 13,976 | [AUEB Enron-Spam](https://nlp.cs.aueb.gr/en/software_data.html): legitimate Enron emails and spam. |
| Ling-Spam | 2,401 / 458 | [AUEB Ling-Spam](https://nlp.cs.aueb.gr/en/software_data.html): legitimate mailing-list emails and spam. |
| Nazario | 0 / 1,565 | [Nazario phishing archive](https://www.monkey.org/~jose/phishing/README.txt): manually classified phishing emails. |
| Nigerian Fraud | 0 / 3,332 | Fraud emails; the [CLAIR fraud collection](https://yale-lily.github.io/downloads/fraud/index.html) is a related original corpus, but the exact lineage is unconfirmed. |
| SpamAssassin | 4,091 / 1,718 | [SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/readme.html): spam and legitimate email for filter testing. |

Counts are based on `results/dataset_audit.csv`. The exact upstream versions and label transformations have not been verified for all six datasets.

## Labels and preprocessing

As explained in `docs/label_policy.md`, label 0 usually means legitimate or non-spam emails, while label 1 can mean spam, fraud or phishing. Supplied labels are preserved and `canonical_label` has not been assigned. Thus, the results reflect classification according to supplied labels rather than independently verified phishing detection.

Zero conventional URL matches and zero uppercase ratios were recorded for Enron and Ling-Spam in `results/feature_source_summary.csv`. Lowercase text and tokenized URL prefixes are documented in Section 7.1 of `docs/methodology.md`. Such formatting details can affect model performance, while the lack of detected URLs does not prove the absence of links in emails.

## Licensing

The Zenodo collection is listed under the CC BY 4.0 license. CC BY 4.0 is also noted by Nazario’s archive. The SpamAssassin README states that message copyright belongs to the original senders. The license specified in the [ACL repository entry for CLAIR](https://www.aclweb.org/aclwiki/CLAIR_collection_of_fraud_email_%28Repository%29) is CC BY-SA 3.0 US, but it cannot automatically be applied to our Nigerian Fraud dataset. The Kaggle license and the remaining source-specific redistribution rights could not be confirmed. No raw email messages are reproduced in the analysis outputs.

## References

1. N. A. Alam, “Phishing email dataset,” *Kaggle*. [Online]. Available: <https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset>.
2. C. Arifa Islam, “Phishing email curated datasets,” *Zenodo*, Sept. 13, 2023. [Online]. Available: <https://doi.org/10.5281/zenodo.8339691>.
3. A. Al-Subaiey, M. Al-Thani, N. A. Alam, K. F. Antora, A. Khandakar, and S. M. A. U. Zaman, “Novel interpretable and robust web-based AI platform for phishing email detection,” *Computers and Electrical Engineering*, vol. 120, part A, Dec. 2024, Art. no. 109625. [Online]. Available: <https://www.sciencedirect.com/science/article/pii/S0045790624005524?via%3Dihub>.
4. A. I. Champa, M. F. Rabbi, and M. F. Zibran, “Why phishing emails escape detection: A closer look at the failure points,” in *12th International Symposium on Digital Forensics and Security (ISDFS)*, 2024, pp. 1–6. doi: 10.1109/ISDFS60797.2024.10527344.
5. A. I. Champa, M. F. Rabbi, and M. F. Zibran, “Curated datasets and feature analysis for phishing email detection with machine learning,” in *3rd IEEE International Conference on Computing and Machine Intelligence (ICMI)*, 2024, pp. 1–7. doi: 10.1109/ICMI60790.2024.10585821.

References 4 and 5 are requested by the Zenodo dataset deposit.
