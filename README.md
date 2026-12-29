<p align="center">
  <img src="assets/cover.png" alt="Cover: a plate of food with coloured speech bubbles tied to its ingredients" width="100%" />
</p>

# Aspect-Based Sentiment Analysis with BERT

A review can be positive about one thing and negative about another. This project uses BERT to find what a sentence talks about, and what the writer thinks of each of those things.

> "The food was delicious, but the prices were a bit high."

Here the opinion on the **food** is positive, while the opinion on the **prices** is negative. A single score for the whole sentence would miss this difference.

## The two tasks

1. **Aspect term extraction (ATE).** Given a sentence, find the terms it gives an opinion on, such as "food" and "prices".
2. **Aspect-based sentiment analysis (ABSA).** Given a sentence and one of its aspect terms, decide whether the opinion is positive, neutral or negative.

If the aspect terms are not already marked in the data, run ATE first and then ABSA. Otherwise, ABSA is enough.

## Getting started

```bash
git clone https://github.com/nicolezattarin/BERT-Aspect-Based-Sentiment-Analysis.git
cd BERT-Aspect-Based-Sentiment-Analysis
sh install.sh
```

> [!NOTE]
> `requirements.txt` also lists `warnings` and `itertools`, which are part of Python. Remove these two lines if the installation stops on them.

The main notebook, [`src/main.ipynb`](src/main.ipynb), covers the text preprocessing, and the training, test and evaluation of both tasks. The eight models were trained separately, and the notebook loads them. You can download them from [Google Drive](https://drive.google.com/drive/folders/1KiQxGk9d3qBKRLzMVLusQ1MhZMcRELqA?usp=sharing).

To train a model yourself:

```bash
cd src
python train_ABTE.py --batch 8 --epochs 5   # aspect term extraction
python train_ABSA.py --batch 8 --epochs 5   # sentiment analysis
```

## Dataset

We use restaurant reviews from the SemEval-2014 ABSA task [2], in the preprocessed version of [1]. The data are CSV files with these columns:

| Column | Content |
| --- | --- |
| Tokens | The sentence, split into tokens |
| Tags | For each token: `0` if it is not an aspect term, `1` if it starts one, `2` if it continues one |
| Polarities | For each token: `0` negative, `1` neutral, `2` positive, `-1` if it is not an aspect term |

## Models

All the models start from `bert-base-uncased` [3], with the implementation by Hugging Face [4]. We compare two ways to adapt it to each task.

**Fine-tuning** updates all the parameters of the pretrained model. It is simple, but not very efficient. Figure from [3]:

<p align="center">
  <img src="src/imgs/fine_tuning.png" alt="BERT pre-training and fine-tuning" width="800" />
</p>

**Adapters** [5, 6] keep the original parameters fixed, and train only a few new ones for each task. Figure from [6]:

<p align="center">
  <img src="src/imgs/adapter_architecture.png" alt="Architecture of an adapter module" width="850" />
</p>

For ATE, the input is the sentence. For ABSA, we add the aspect term at the end of the sentence:

```text
['w1', 'w2', 'w3', ..., 'wN', '[CLS]', 'aspect']
```

### Training

We train with AdamW [7] in PyTorch [8], with and without a learning rate scheduler.

| | ATE | ABSA |
| --- | --- | --- |
| Batch size | 8 | 8 |
| Epochs | 5 | 5 |
| Learning rate | $3 \cdot 10^{-5}$ | $10^{-5}$ |
| Scheduler | Linear | Constant after a warm-up |

The learning rate is lower for ABSA because its training is less stable.

## Results

### Aspect term extraction

The best balance between bias and variance comes from the adapter with the scheduler.

| Test set | Precision | Recall | F1 | Tokens |
| --- | --- | --- | --- | --- |
| Not an aspect term | 0.98 | 0.99 | 0.98 | 65,477 |
| Start of an aspect term | 0.70 | 0.68 | 0.69 | 4,022 |
| Rest of an aspect term | 0.83 | 0.61 | 0.70 | 2,141 |
| **Macro average** | 0.83 | 0.76 | 0.79 | 71,640 |
| **Weighted average** | 0.96 | 0.96 | 0.96 | 71,640 |

The accuracy is 0.96 on both the test and the training set. It is high mostly because most tokens are not aspect terms, so the F1 scores of the aspect terms say more about the model.

<details>
<summary>Results on the training set</summary>

| Training set | Precision | Recall | F1 | Tokens |
| --- | --- | --- | --- | --- |
| Not an aspect term | 0.98 | 0.99 | 0.98 | 227,086 |
| Start of an aspect term | 0.69 | 0.66 | 0.68 | 11,416 |
| Rest of an aspect term | 0.78 | 0.67 | 0.72 | 4,710 |
| **Macro average** | 0.82 | 0.77 | 0.79 | 243,212 |
| **Weighted average** | 0.96 | 0.96 | 0.96 | 243,212 |

</details>

These are the terms that the model finds:

<p align="center">
  <img src="src/results_ABTE/adapter_extracted_terms_wordcloud.png" alt="Word cloud of the extracted aspect terms" width="800" />
</p>

### Aspect-based sentiment analysis

Confusion matrices on the test set:

<p align="center">
  <img src="src/results_ABSA/CMatrix_test.png" alt="Confusion matrices of the sentiment models on the test set" width="500" />
</p>

Some examples, with the original text of the reviews:

| Review | Aspect | Prediction |
| --- | --- | --- |
| "they make the BEST spice tuna roll in town, and the asian salad is ok" | tuna | Positive |
| "the food is fantastic, but the prices were too high" | prices | Negative |
| "the food is fantastic, but the prices were too high" | food | Positive |
| "the chicken tastes like plastic, even tough they make the best" | chicken | Negative |

## References

1. [*Aspect-Term-Extraction-and-Analysis*](https://github.com/1tangerine1day/Aspect-Term-Extraction-and-Analysis).
2. M. Pontiki, D. Galanis, J. Pavlopoulos, H. Papageorgiou, I. Androutsopoulos and S. Manandhar. *SemEval-2014 Task 4: Aspect Based Sentiment Analysis*. SemEval 2014, 27-35.
3. J. Devlin, M.-W. Chang, K. Lee and K. Toutanova. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
4. [Hugging Face BERT models](https://huggingface.co/docs/transformers/model_doc/bert).
5. J. Pfeiffer et al. *AdapterHub: A Framework for Adapting Transformers*. [EMNLP 2020: Systems Demonstrations](https://www.aclweb.org/anthology/2020.emnlp-demos.7).
6. N. Houlsby et al. *Parameter-Efficient Transfer Learning for NLP*. [arXiv:1902.00751](https://arxiv.org/abs/1902.00751)
7. I. Loshchilov and F. Hutter. *Decoupled Weight Decay Regularization*. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
8. A. Paszke et al. *PyTorch: An Imperative Style, High-Performance Deep Learning Library*. [NeurIPS 2019](http://papers.neurips.cc/paper/9015-pytorch-an-imperative-style-high-performance-deep-learning-library.pdf).

## Acknowledgements

The general structure of the models, such as the padding and the construction of the dataset, comes from [1]. We reorganized it into classes that are easier to use, replaced Adam with AdamW, and added the learning rate scheduler and the adapters. We also added a detailed analysis of the results.

## License

Released under the [MIT License](LICENSE).
