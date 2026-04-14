## Introduction

This project trains a small Transformer encoder from scratch on the GLUE SST-2
sentiment classification dataset. The model uses a hidden size of $d_\text{model} = 128$,
two encoder layers, and four attention heads per layer. The Streamlit
interpretability dashboard exposes token-level attention heatmaps and head-wise
entropy metrics over training.

By a "head biography" we mean a qualitative description of what a specific
attention head appears to do: which tokens it tends to focus on, whether it is
position- or content-sensitive, and how sharp or diffuse its attention is over
time. This report summarizes observations for three representative heads, based
on heatmap screenshots captured from the dashboard and the attention entropy
metrics logged during training.

All figures referenced below are screenshots exported from the Streamlit app
and saved under `reports/figures/`.

---

## Layer 0, Head 0 – Local Positional Context

### Qualitative behavior

For Layer 0, Head 0 we often see a predominantly local, near-diagonal
attention pattern. In sentences such as:

- "This movie was surprisingly good and well-acted."
- "The plot was thin but the acting was excellent."

the head places most of its mass either on the previous token or within a
small window around the current token. Function words ("was", "and", "but")
receive moderate attention, but the head does not strongly lock onto specific
sentiment words by itself.

Figure 1 illustrates this behavior for a positive sentence:

- **Figure 1.** `figures/layer0_head0_local_context_positive.png` – Heatmap for
	Layer 0, Head 0 showing a strong band near the diagonal, with slightly
	elevated attention between adjacent tokens.

### Positional vs. semantic specialization

Head (0, 0) behaves like a generic "local context" head. It primarily encodes
short-range dependencies and positional relationships (token-to-previous-token
or token-to-next-token) rather than clearly tracking sentiment-bearing words.
This makes sense in the first layer, where the model is still building basic
contextualized representations.

### Entropy over training

From `logs/training_metrics.csv`, the attention entropy for Layer 0, Head 0
starts near $\approx 1.6$ nats early in training (relatively sharp attention)
and later values cluster around $\approx 2.9$ nats (more diffuse attention).
This suggests the head initially concentrates strongly on a few positions, then
spreads its mass more broadly as the model learns richer patterns, consistent
with a head that provides flexible local context rather than always locking
onto a single neighbor.

---

## Layer 0, Head 3 – Sentiment and Emphasis Words

### Qualitative behavior

Layer 0, Head 3 shows clearer sensitivity to sentiment and emphasis words. In
positive sentences like:

- "This movie was surprisingly good and well-acted."

the heatmaps typically show strong attention from many positions toward words
such as "good" and "well-acted". In negative sentences (e.g., "This was a
terrible, boring film."), we see attention concentrate on words like
"terrible" and "boring".

Figure 2 and Figure 3 illustrate these patterns:

- **Figure 2.** `figures/layer0_head3_positive_sentiment.png` – Head (0, 3)
	strongly attends to "good" and "well-acted" across multiple query tokens.
- **Figure 3.** `figures/layer0_head3_negative_sentiment.png` – The same head
	in a negative example, focusing on tokens such as "terrible" and "boring".

### Positional vs. semantic specialization

Unlike Head (0, 0), Head (0, 3) appears more content-driven. While there is
still a diagonal component, the darkest cells in the heatmaps line up with
salient sentiment words rather than merely adjacent positions. This suggests
that the head contributes directly to extracting sentence-level sentiment cues
early in the encoder stack.

### Entropy over training

Entropy for Head (0, 3) follows a similar numerical range to the other heads,
moving from roughly $1.6$ to the high-$2.x$ range in the recorded metrics. In
practice, the heatmaps in Figures 2–3 still show relatively low-entropy,
peaked patterns focused on a few key tokens, indicating that the head often
concentrates its mass on sentiment words even when the global entropy value is
moderate.

---

## Layer 1, Head 1 – Sentence-Level Aggregation via [CLS]

### Qualitative behavior

In deeper layers, several heads begin to treat the special classification
token [CLS] as a central aggregator. For Layer 1, Head 1, we observed:

- Strong attention from [CLS] to many content words across the sentence.
- Non-[CLS] tokens attending back to [CLS] with moderate strength.

For example, in the sentence "This movie was surprisingly good and
well-acted.", [CLS] attends broadly to "movie", "surprisingly", "good", and
"well-acted", while those tokens, in turn, assign non-trivial weight back to
[CLS].

- **Figure 4.** `figures/layer1_head1_cls_aggregation.png` – Heatmap for Layer
	1, Head 1 showing [CLS] attending broadly to key content tokens and vice
	versa.

### Positional vs. semantic specialization

Head (1, 1) seems to specialize in building a sentence-level summary at the
[CLS] position. Its behavior is more global than the Layer 0 heads: distances
in position matter less than whether a token is informative for sentiment. This
pattern is typical for classification models where the [CLS] representation is
fed into the final prediction layer.

### Entropy over training

The entropy values for Layer 1 heads, including Head (1, 1), are in the same
ballpark as those in Layer 0 (moving from roughly $1.6$ toward $2.9$). The
combination of moderately high entropy and clearly structured heatmaps suggests
that the head spreads attention over multiple informative tokens rather than
collapsing onto a single word, which is appropriate for aggregating sentiment
information from different parts of the sentence.

---

## Overall Interpretation and Lessons

Across these three heads we see a familiar division of labor:

- **Local-context head (Layer 0, Head 0):** focuses on short-range positional
	relationships and builds basic contextual embeddings.
- **Content-sensitive sentiment head (Layer 0, Head 3):** highlights explicit
	sentiment and emphasis words in both positive and negative examples.
- **Global aggregation head (Layer 1, Head 1):** uses [CLS] as a hub to gather
	information from multiple important tokens across the sentence.

The entropy curves in `logs/training_metrics.csv` indicate that all heads start
with relatively sharp, low-entropy attention and then become more diffuse as
training progresses, allowing them to capture richer patterns while still
showing clear qualitative structure in the heatmaps.

From an interpretability perspective, this exercise reinforces a few key
points:

1. Even small Transformer encoders quickly develop heads that resemble known
	 patterns from larger language models (local, content-sensitive, and
	 [CLS]-centric heads).
2. Head-wise entropy is a useful scalar summary but must be interpreted
	 together with qualitative visualizations: heads with similar entropies can
	 play very different roles.
3. Having an interactive dashboard makes it straightforward to connect
automated metrics to concrete token-level behaviors, enabling more confident
debugging and explanation of model predictions.

The figures and observations in this report are based on the same artifacts
and metrics that power the Streamlit app, ensuring that the "head biographies"
reflect the actual trained model used elsewhere in the project.
