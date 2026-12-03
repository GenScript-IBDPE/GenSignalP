# GenSignalP
GenSignalP: signal peptide prediction with frozen protein language models and decoupled context windows

By Ning Zhang, Sijie Yao, Gen Li, Dongliang Liu, Long Fan, Huiming Ge

GenSignalP predicts the signal peptide type (NO_SP, Sec/SPI, Sec/SPII, Tat/SPI, Tat/SPII, Sec/SPIII) and the cleavage site of a protein sequence, given its kingdom (Eukarya, Gram-negative, Gram-positive or Archaea). Three protein language models (ProtT5-XL, ESM-2-3B and ProstT5) stay frozen throughout. Each is combined with 14 decoupled pairs of prediction window W and context window C, which gives 42 BiLSTM-CRF components. Per-kingdom learned soft-voting weights merge the components into a single CRF, and Viterbi decoding gives the prediction.

# Dataset

| Source name                | Name for this work | Used for                                                    | Protein number | Source                                                                                                                               |
| -------------------------- | ------------------ | ----------------------------------------------------------- | -------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| SignalP 6.0 training set   | Benchmark dataset  | Training and benchmark evaluation (nested cross-validation) | 20,290         | [signalp-6.0/data/train_set.fasta](https://github.com/fteufel/signalp-6.0/blob/main/data/train_set.fasta); 10.1038/s41587-021-01156-3 |
| UniProtKB/Swiss-Prot       | Independent688     | Independent test set                                        | 688            | 10.1093/nar/gkae1010                                                                                                                 |
| Sanaboyana & Elcock (2024) | Structure57        | Consistency with predicted structures                       | 57             | 10.1016/j.jmb.2023.168393                                                                                                            |

# Methodology

For details on GenSignalP training and testing, please see the accompanying paper (coming soon).

# Citing this work

Coming soon.
