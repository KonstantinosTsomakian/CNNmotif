### CNNmotif

CNNmotif is a deep-learning inspired framework that predicts binding of transcription factors given genomic sequences.

CNNmotif is implemented in python and consists of two main parts:
* A Convolutional Neural Network that is trained in a known set of sequences with the binding information known apriori.
* A downstream motif search section that given a set of sequences and a pre-trained CNN model extracts potential regulary motifs from the sequences.

<p align="center">
  <img src="figures/CNNmotif.png" width="600"><br>
  <em>Figure 1. A) CNNmotif model prediction results trained on a synthetic dataset whrere TATCGTGC motif was integrated. B)Sequence motifs learned by the first convolutional layer of the CNN., C) Clustered motifs.</em>
</p>