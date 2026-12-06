"""Build the IEEE-style report (HTML -> PDF via headless Edge)."""
import base64
import json
import os
import subprocess
import sys

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P2 = os.path.join(BASE, "phase2")
RES = os.path.join(P2, "results")
FIG = os.path.join(P2, "figures")
OUT_HTML = os.path.join(P2, "report", "Phase2_Report.html")
OUT_PDF = os.path.join(P2, "report", "Phase2_Report.pdf")
os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def img64(name):
    path = os.path.join(FIG, name)
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def ms(g, col):
    return f"{g[col].mean():.3f}±{g[col].std(ddof=0):.3f}"


def load():
    R2 = pd.read_csv(os.path.join(RES, "task2_runs.csv"))
    R3 = pd.read_csv(os.path.join(RES, "task3_runs.csv"))
    A = pd.read_csv(os.path.join(RES, "advanced_runs.csv"))
    with open(os.path.join(RES, "task2_agreement.json"), encoding="utf-8") as f:
        ag = json.load(f)
    with open(os.path.join(RES, "task4_results.json"), encoding="utf-8") as f:
        t4 = json.load(f)
    with open(os.path.join(RES, "task1_results.json"), encoding="utf-8") as f:
        t1 = json.load(f)
    return R2, R3, A, ag, t4, t1


def emotion_table(R2):
    rows = []
    for target, label in [("human", "Human"), ("qwen", "Qwen")]:
        for enc in ["e5", "w2v"]:
            for model in ["lr", "mlp"]:
                g = R2[(R2.target == target) & (R2.encoder == enc) &
                       (R2.model == model) & (R2.n_classes == 12)]
                if len(g) == 0:
                    continue
                rows.append(f"<tr><td>{label}</td><td>{enc.upper()}</td><td>{model.upper()}</td>"
                            f"<td>{ms(g,'macro_f1')}</td><td>{ms(g,'uar')}</td>"
                            f"<td>{ms(g,'accuracy')}</td></tr>")
    return "\n".join(rows)


def genre_table(R3):
    rows = []
    for enc in ["e5", "w2v"]:
        for model in ["lr", "mlp"]:
            g = R3[(R3.encoder == enc) & (R3.model == model)]
            if len(g) == 0:
                continue
            rows.append(f"<tr><td>{enc.upper()}</td><td>{model.upper()}</td>"
                        f"<td>{ms(g,'clip_macro_f1_supported')}</td>"
                        f"<td>{ms(g,'ep_macro_f1_supported')}</td>"
                        f"<td>{ms(g,'ep_uar')}</td><td>{ms(g,'ep_accuracy')}</td></tr>")
    return "\n".join(rows)


def adv_table(A):
    rows = []
    for method, label in [("qwen_baseline", "Qwen baseline"), ("forward_correction", "Forward correction")]:
        g = A[A.method == method]
        rows.append(f"<tr><td>{label}</td><td>{ms(g,'macro_f1')}</td>"
                    f"<td>{ms(g,'uar')}</td><td>{ms(g,'accuracy')}</td></tr>")
    return "\n".join(rows)


def best_mean(df, metric="macro_f1_supported", keys=("encoder", "model", "target", "n_classes")):
    """Best configuration by mean metric across seeds, returned as a row with means."""
    g = df.groupby(list(keys), dropna=False)[metric].mean().reset_index()
    top = g.sort_values(metric).iloc[-1]
    sub = df.copy()
    for k in keys:
        sub = sub[sub[k] == top[k]]
    return pd.Series({**{k: top[k] for k in keys},
                      "macro_f1": sub.macro_f1.mean(),
                      "macro_f1_supported": sub.macro_f1_supported.mean(),
                      "uar": sub.uar.mean(),
                      "accuracy": sub.accuracy.mean()})


def build():
    R2, R3, A, ag, t4, t1 = load()
    b2 = best_mean(R2[R2.n_classes == 12])
    b2h = best_mean(R2[(R2.n_classes == 12) & (R2.target == "human")])
    b2q = best_mean(R2[(R2.n_classes == 12) & (R2.target == "qwen")])
    b7 = best_mean(R2[R2.n_classes == 7])
    b7h = best_mean(R2[(R2.n_classes == 7) & (R2.target == "human")])
    b7q = best_mean(R2[(R2.n_classes == 7) & (R2.target == "qwen")])
    b7w = best_mean(R2[(R2.n_classes == 7) & (R2.target == "human") & (R2.encoder == "w2v")])
    g3e = R3[(R3.encoder == "e5") & (R3.model == "mlp")]
    g3w = R3[(R3.encoder == "w2v") & (R3.model == "mlp")]
    b3 = pd.Series({"encoder": "w2v", "model": "mlp",
                    "ep_macro_f1_supported": g3w.ep_macro_f1_supported.mean(),
                    "ep_uar": g3w.ep_uar.mean()})
    ba = A.sort_values("macro_f1").iloc[-1]
    corr = t1["correction"]
    gap7 = b7h.macro_f1_supported - b7q.macro_f1_supported
    gapuar7 = b7h.uar - b7q.uar
    pq = t4["permutation_qwen"]["p_value"]
    ph = t4["permutation_human"]["p_value"]
    pq5 = t4["permutation_qwen_min5"]["p_value"]
    ph5 = t4["permutation_human_min5"]["p_value"]

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>DLP Phase 2 Report</title>
<style>
@page {{ size: A4; margin: 0.52in 0.55in 0.5in 0.55in; }}
* {{ box-sizing: border-box; }}
body {{ font-family: "Times New Roman", Times, serif; font-size: 9.0pt; line-height: 1.16;
        color: #111; margin: 0; }}
.title {{ column-span: all; text-align: center; margin: 0 0 2pt 0; }}
.title h1 {{ font-size: 17pt; margin: 0 0 3pt 0; line-height: 1.12; }}
.authors {{ font-size: 10pt; margin: 0 0 1pt 0; }}
.affil {{ font-size: 8.6pt; font-style: italic; margin: 0 0 6pt 0; }}
.abstract {{ column-span: all; font-size: 8.8pt; margin: 0 8% 6pt 8%; text-align: justify; }}
.abstract b {{ font-style: italic; }}
.columns {{ column-count: 2; column-gap: 0.22in; text-align: justify; }}
h2 {{ font-size: 10pt; font-variant: small-caps; margin: 7pt 0 2pt 0; break-after: avoid; }}
h3 {{ font-size: 9.4pt; font-style: italic; margin: 5pt 0 1pt 0; break-after: avoid; }}
p {{ margin: 0 0 3.2pt 0; }}
.eq {{ text-align: center; margin: 3pt 0; font-style: italic; }}
figure {{ margin: 3pt 0 4pt 0; break-inside: avoid; }}
figure img {{ width: 100%; }}
figure.wide {{ column-span: all; }}
figure.wide img {{ width: 86%; display: block; margin: 0 auto; }}
figcaption {{ font-size: 7.9pt; margin-top: 1.5pt; text-align: justify; }}
table {{ width: 100%; border-collapse: collapse; font-size: 7.7pt; margin: 2pt 0 4pt 0;
         break-inside: avoid; }}
th, td {{ padding: 1.1pt 2pt; text-align: center; }}
thead tr {{ border-top: 0.8pt solid #000; border-bottom: 0.5pt solid #000; }}
tbody tr:last-child {{ border-bottom: 0.8pt solid #000; }}
td:first-child, th:first-child {{ text-align: left; }}
.caption {{ font-size: 7.9pt; margin: 0 0 3pt 0; }}
.refs {{ font-size: 7.6pt; }}
.refs p {{ margin: 0 0 1.8pt 0; padding-left: 11pt; text-indent: -11pt; }}
.small {{ font-size: 8.3pt; }}
.kw {{ font-size: 8.4pt; margin: 2pt 0 6pt 0; }}
</style></head><body>

<div class="title">
<h1>Cheap Labels, Coarse Gains: Emotion Recognition in Urdu Podcasts with Multilingual Encoders and Noisy LLM Supervision</h1>
<div class="authors">Muhammad Hamza (P230577)</div>
<div class="affil">Department of Data Science &amp; Artificial Intelligence &middot; DLP Phase 2</div>
</div>

<div class="abstract"><b>Abstract</b>—Emotion recognition in low-resource spoken languages is constrained by scarce human annotation. We study 50,319 Urdu podcast clips from 306 episodes, of which 49,713 carry a human emotion label and 50,051 a Qwen-generated label; each clip also has an episode-level genre. We harmonise 60 distinct raw human emotion strings into 12 classes and 90 raw genre strings into 13 genres, build episode-level genre-stratified splits for three seeds, and compare two text encoders (multilingual-e5-base and domain-trained Word2Vec) with two classifiers (logistic regression and an MLP). All models are evaluated on human-labelled held-out episodes, including those trained on Qwen labels. E5 gives the strongest 7-class emotion model (macro-F1 {b7h.macro_f1_supported:.3f} vs {b7w.macro_f1_supported:.3f} for Word2Vec). At 7-class granularity Qwen-trained models come close in macro-F1 ({b7q.macro_f1_supported:.3f}) but have lower UAR ({b7q.uar:.3f} vs {b7h.uar:.3f}) and label 90% of clips <i>neutral</i> against 60% for humans (Cohen's &kappa;={ag['cohen_kappa_12']:.3f}); at 12 classes they cannot represent five human emotions. Genre is much easier at episode level (macro-F1 {b3.ep_macro_f1_supported:.3f}), where Word2Vec+MLP slightly exceeds E5 on average but is far less stable across seeds. Forward loss correction on the estimated Qwen&rarr;human noise matrix raises UAR from {A[A.method=='qwen_baseline'].uar.mean():.3f} to {A[A.method=='forward_correction'].uar.mean():.3f} but lowers macro-F1 from {A[A.method=='qwen_baseline'].macro_f1.mean():.3f} to {A[A.method=='forward_correction'].macro_f1.mean():.3f}, so it recovers minority emotions at the cost of majority-class precision; a human-labelled set remains necessary for fine-grained Urdu emotion recognition. A Streamlit app with cached E5 inference, downloadable predictions, 5-minute trends and a per-clip timeline accompanies the paper.</div>
<div class="kw"><b>Index Terms</b>—emotion recognition, Urdu, multilingual E5, noisy labels, forward correction, podcast analytics</div>

<div class="columns">

<h2>I. Introduction</h2>
<p>Podcasts are one of the fastest-growing Urdu-language media, yet automatic emotion analytics for them lag far behind English. Two obstacles dominate. First, Urdu is low-resource: labelled affect data are scarce, and annotator time is expensive. Second, the annotation that exists is heterogeneous, with free-text emotion and genre strings produced by different annotators. Large language models (LLMs) appear to offer a way out by labelling at scale, but their labels may be systematically biased and correlated with their own pretraining, so the central question is not whether an LLM can label, but whether its labels can <i>replace</i> human labels.</p>
<p>This paper reports Phase 2 of our Urdu podcast emotion project. We ask four questions. (1) Which text representation transfers best to Urdu podcast emotions: a multilingual transformer or a corpus-trained embedding? (2) Can Qwen labels replace human labels for emotion classification? (3) How do emotions vary across genres and over the course of an episode? (4) Can noise-transition modelling recover part of the gap when only Qwen labels are available?</p>
<p>Our contributions are: a reproducible harmonisation of the released 306-episode corpus into 12 emotions and 13 genres; an episode-level, genre-stratified evaluation protocol over three seeds; a head-to-head comparison of two encoders and two classifiers under human and Qwen supervision; a temporal analysis with bootstrap confidence intervals, transition matrices and permutation tests; a forward loss-correction component for noisy LLM labels; and a deployed Streamlit application.</p>

<h2>II. Related Work</h2>
<p>Transformer encoders pretrained on multilingual text, including XLM-R and its E5 derivative, are the current default for cross-lingual transfer [1], [2]. For Urdu specifically, most affect work relies on translated lexicons or small curated datasets; podcast speech adds spontaneous code-switching, music beds and long episodes. Prior affect benchmarks and multimodal corpora [5], [6] are overwhelmingly English and conversational, so they do not transfer directly to long-form Urdu podcasts. Learning with noisy labels is classically addressed with noise-transition matrices and loss correction [3], [4]. LLM-generated labels behave like a noisy annotator whose errors are correlated with prompt and domain, so the transition-matrix view is a natural fit. In contrast to work that treats LLM labels as ground truth, we keep human labels as the only evaluation target.</p>

<h2>III. Data and Label Harmonisation</h2>
<p>The released corpus contains 306 annotated episodes of <i>Kamran Khan On My Radar</i>, split into 50,319 deduplicated clips of about 24 seconds. Of these, 49,713 clips have a human emotion label and 50,051 have a Qwen emotion label; each clip also has a human transcript and a reference ASR transcript, while genres are episode-level. We normalise 60 distinct raw human emotion strings into 12 classes (<i>neutral, anger, sad, happy, hopeful, sarcastic, contempt, excited, surprise, sympathetic, disgust, fear</i>) and 90 raw genre strings into 13 genres; 13 ambiguous emotion strings (71 clips) and 13 ambiguous genre strings are left unmapped. In total 606 clips lack a usable human label, 535 of them because the raw annotation is missing. <i>Food</i> is outside the 13-genre label space; <i>Fitness</i> occurs in one clip and in no episode after episode-level voting, so it has zero support in every split. For comparison with Qwen we also use a deterministic 7-class projection (e.g., happy/hopeful/excited&rarr;happiness, sad/sympathetic&rarr;sadness).</p>
<p>The label distribution is strongly imbalanced: 59.7% of clips are <i>neutral</i>, anger 6.9%, happy 5.2%, hopeful 5.0%, sad 4.7%, sarcastic 4.1%, contempt 4.1%, excited 2.5%, surprise 2.1%, sympathetic 1.8%, disgust 1.5%, fear 1.2%. Genre is dominated by Politics (140 episodes), followed by Business (52), Social/Cultural Issues (31) and Showbiz (28); five genres have fewer than ten episodes. We therefore report macro-F1 over supported classes as well as over all classes, and we never tune on test episodes.</p>
<p><b>Splits.</b> Episodes, not clips, are the sampling unit. For each seed we stratify episodes by genre and allocate 65/15/20% to train/validation/test, keeping one-episode genres in train and giving two-episode genres one test episode. This prevents speaker and topic leakage between splits. All results are mean&plusmn;std over seeds 0, 1 and 2.</p>

<h2>IV. Method</h2>
<h3>A. Encoders</h3>
<p><b>E5.</b> We use <i>multilingual-e5-base</i>, a 12-layer XLM-R base model, exported to ONNX and quantised to int8. Clips are tokenised to at most 160 subwords, passed through the encoder, mean-pooled over the attention mask and L2-normalised. Inference runs on CPU at 5&ndash;10 clips/s.</p>
<p><b>Word2Vec.</b> A skip-gram model (300 dimensions, window 6, negative 10, 8 epochs) is trained on the 50k transcripts and clips are represented by the normalised mean of their token vectors. This is a domain-specific, interpretable baseline with no pretraining.</p>
<h3>B. Classifiers</h3>
<p>We train multinomial logistic regression with balanced class weights and a one-hidden-layer MLP (768&rarr;256&rarr;12, ReLU, dropout 0.25, Adam, early stopping on validation macro-F1). Because the host machine's application-control policy blocks unsigned PyTorch binaries, the MLP is implemented in NumPy with the same architecture, softmax loss, class weights and early stopping; a gradient check confirms correctness. The PyTorch equivalent is included in the repository.</p>
<h3>C. Temporal analysis</h3>
<p>For each genre we bin clips into 5-minute windows from episode start and compute emotion shares, with percentile bootstrap CIs over episodes (400 resamples). Transition matrices estimate P(next emotion | current emotion) within episodes. A permutation test (1,000 permutations of genre labels over episodes) tests whether the maximum pairwise Jensen&ndash;Shannon divergence between genre emotion distributions exceeds chance.</p>
<h3>D. Noisy-label correction</h3>
<p>Let <i>T<sub>jk</sub></i>=P(Qwen=k | human=j) be estimated on training and validation episodes. A 7-class MLP trained on Qwen labels outputs <i>p<sub>&theta;</sub>(y|x)</i>; forward correction replaces the loss target with <i>p<sub>&theta;</sub>(y|x)<sup>&#8868;</sup>T</i> [3]. At test time we compare corrected and uncorrected posteriors on human-labelled held-out episodes.</p>

<h2>V. Results</h2>
<h3>A. Emotion classification</h3>
<p>Table I reports 12-class results. The best human-trained model is {b2h.encoder.upper()}+{b2h.model.upper()} with macro-F1 {b2h.macro_f1_supported:.3f}&plusmn;{R2[(R2.target=='human')&(R2.encoder==b2h.encoder)&(R2.model==b2h.model)&(R2.n_classes==12)].macro_f1_supported.std(ddof=0):.3f} and UAR {b2h.uar:.3f}. E5 and Word2Vec are within about two points at this granularity, and the MLP adds only one to two points over logistic regression. In the 7-class setting E5+MLP reaches {b7h.macro_f1_supported:.3f} macro-F1, while Word2Vec+MLP reaches {b7w.macro_f1_supported:.3f}, a consistent E5 advantage of about two points. The fine-grained 12-class distinctions (sarcastic vs contempt, hopeful vs excited) are the main difficulty; collapsing them into seven classes raises the best score to {b7.macro_f1_supported:.3f}.</p>

<table>
<caption class="caption"><b>TABLE I.</b> 12-class emotion classification on human-labelled held-out episodes (mean&plusmn;std over 3 seeds).</caption>
<thead><tr><th>Train labels</th><th>Enc.</th><th>Clf.</th><th>Macro-F1</th><th>UAR</th><th>Acc.</th></tr></thead>
<tbody>{emotion_table(R2)}</tbody></table>

<p><b>Qwen versus human labels.</b> Qwen labels are severely imbalanced: {100*ag['qwen_neutral_share']:.1f}% of clips are labelled <i>neutral</i> versus {100*ag['human_neutral_share']:.1f}% for humans. Agreement is low (Cohen's &kappa;={ag['cohen_kappa_12']:.3f} for 12 classes; {ag['cohen_kappa_7']:.3f} for the 7-class projection). At 7 classes, Qwen-trained E5+MLP reaches {b7q.macro_f1_supported:.3f} macro-F1 against {b7h.macro_f1_supported:.3f} for human labels, a gap of {gap7:.3f}, and UAR falls from {b7h.uar:.3f} to {b7q.uar:.3f}. Qwen-trained models have higher accuracy because they default to the majority class. At 12 classes the best Qwen-trained model reaches {b2q.macro_f1_supported:.3f} against {b2h.macro_f1_supported:.3f}; five human emotions have no Qwen counterpart, so their F1 is zero by construction. This is our central negative result: Qwen labels are a usable coarse signal but not a drop-in replacement for fine-grained human annotation.</p>

<h3>B. Genre classification</h3>
<p>Table II shows that clip-level genre classification is weak, as expected when the label is episode-level, but averaging clip probabilities within an episode raises episode-level scores to {b3.ep_macro_f1_supported:.3f} macro-F1 and {b3.ep_uar:.3f} UAR for {b3.encoder.upper()}+{b3.model.upper()}, versus {g3e.ep_macro_f1_supported.mean():.3f} and {g3e.ep_uar.mean():.3f} for E5+MLP. The Word2Vec advantage is not stable: its seed standard deviation is {g3w.ep_macro_f1_supported.std(ddof=0):.3f} against {g3e.ep_macro_f1_supported.std(ddof=0):.3f} for E5+MLP, and its best single run reaches {g3w.ep_macro_f1_supported.max():.3f}. Politics and Showbiz are classified reliably and Business is moderate; Crime, Information Technology and the one- or two-episode genres are not, and the confusion matrix shows Politics acting as an attractor for Social/Cultural and Religious clips.</p>

<table>
<caption class="caption"><b>TABLE II.</b> Genre classification (13 classes, mean&plusmn;std over 3 seeds).</caption>
<thead><tr><th>Enc.</th><th>Clf.</th><th>Clip F1</th><th>Episode F1</th><th>Episode UAR</th><th>Episode Acc.</th></tr></thead>
<tbody>{genre_table(R3)}</tbody></table>

<figure class="wide"><img src="{img64('fig_trends_report.png')}" alt="trends">
<figcaption><b>Fig. 1.</b> Human 7-class emotion shares in 5-minute bins for the six largest genres. Shaded bands are 95% bootstrap CIs over episodes. Neutral dominates most bins; Politics and Crime carry the largest anger and sadness shares, while happiness is concentrated in Showbiz and Sports.</figcaption></figure>

<h3>C. Emotion dynamics</h3>
<p>Fig. 1 shows the genre&times;time emotion mix. Neutral is the modal state in 232 of 261 genre-by-bin cells and in every genre overall; the main exception is Sports, where happiness and anger dominate late in episodes. Crime begins with the highest anger share (25%) and Sports with the highest happiness share (42%), while Showbiz carries a persistent happiness component (23% at the start, peaking at 41%); Politics shows the largest sadness increase (4% to 17%). Transition matrices are strongly diagonal for <i>neutral</i> (0.73), <i>happiness</i> (0.38) and <i>disgust</i> (0.34), while <i>surprise</i> and <i>fear</i> are transient (diagonal 0.16 and 0.17). Averaged over genres, every emotion reverts to neutral with probability 0.32&ndash;0.40; the strongest off-diagonal flows are happiness&rarr;neutral (0.40) and surprise&rarr;neutral (0.40), but genre-specific matrices vary widely (the neutral column ranges from 0.11 to 0.81), so these averages are only a summary. The all-genre permutation test is not significant (Qwen p={pq:.3f}, human p={ph:.3f}) because one-episode genres make the maximum pairwise JS statistic extremely noisy. Restricting to the eight genres with at least five episodes gives p={pq5:.3f} for Qwen labels and p={ph5:.3f} for human labels: genre composition carries real signal, but human emotion mixes overlap substantially across genres. Beyond 100 minutes support thins quickly: Politics has up to 18 episodes, Religious and Social/Cultural up to 7, and the rest four or fewer, so we do not interpret the extreme tails.</p>

<h3>D. Noise correction</h3>
<p>Fig. 2 shows the estimated 7-class noise matrix. Qwen's errors are highly structured: human <i>happiness</i>, <i>anger</i>, <i>sadness</i> and <i>disgust</i> clips are overwhelmingly mapped to <i>neutral</i> (0.61&ndash;0.89); only 0.9% of human <i>disgust</i> clips keep Qwen's <i>disgust</i> label. Forward correction raises UAR from {A[A.method=='qwen_baseline'].uar.mean():.3f} to {A[A.method=='forward_correction'].uar.mean():.3f} and improves F1 for <i>happiness</i> (0.248&rarr;0.311) and <i>disgust</i> (0.021&rarr;0.167), but the corrected model almost never predicts <i>neutral</i>, whose F1 collapses from 0.662 to 0.000, so macro-F1 falls from {A[A.method=='qwen_baseline'].macro_f1.mean():.3f} to {A[A.method=='forward_correction'].macro_f1.mean():.3f} (Table III). Because the neutral diagonal is 0.96, training with p&theta;(y|x)<sup>&top;</sup>T pushes the model away from <i>neutral</i>; the correction converts the majority class into a void. This is a second negative result. Forward correction recovers minority emotions only by sacrificing the class that dominates real usage, and a calibrated or softer correction is needed before it can replace human supervision.</p>

<figure><img src="{img64('fig_noise_matrix.png')}" alt="noise">
<figcaption><b>Fig. 2.</b> Estimated 7-class transition matrix P(Qwen | human) on training and validation episodes. Rows sum to one; the strong neutral column shows Qwen's bias toward the majority class.</figcaption></figure>

<table>
<caption class="caption"><b>TABLE III.</b> Forward loss correction vs Qwen baseline (7 classes, 3 seeds, evaluated on human labels).</caption>
<thead><tr><th>Method</th><th>Macro-F1</th><th>UAR</th><th>Accuracy</th></tr></thead>
<tbody>{adv_table(A)}</tbody></table>

<h3>E. Embedding analysis</h3>
<p>The autoencoder compresses 768-D E5 vectors to 32 dimensions with a final reconstruction MSE of {t1['ae_final_mse']:.4f}. The t-SNE plot shows emotion clusters that overlap heavily between happy/hopeful/excited and between sarcastic/contempt, which explains the confusion matrix. Genre clusters are slightly tighter, consistent with genre being the easier target. Replacing the original ASR transcript with the corrected transcript changes {100*(1-corr['exact_same_share']):.1f}% of clips, and the mean cosine similarity between original and corrected E5 embeddings is {corr['mean_cosine_e5']:.4f}; downstream emotion accuracy moves by only about half a point (13.9% to 13.4%). Transcript correction is therefore not the bottleneck.</p>

<h2>VI. Error Analysis and Discussion</h2>
<p>Errors concentrate in three places. First, the 12-class MLP under-predicts <i>neutral</i>: only 12% of neutral clips are recovered, although 77% of clips predicted neutral are correct; the balanced loss pushes ambiguous clips into minority classes such as <i>hopeful</i>, <i>disgust</i> and <i>surprise</i>. Second, the happiness family is mutually confused: <i>hopeful</i> has 0.39 recall but 0.14 precision, and <i>happy</i> 0.34 and 0.23. Third, sarcasm, contempt and disgust share negative lexical cues and are confused with anger, while <i>fear</i> is recalled at 0.37 but with 0.06 precision. The model separates broad polarity but not fine-grained affect.</p>
<p>The Qwen result is robust across encoders, classifiers and seeds, though its size depends on granularity. At seven classes the macro-F1 gap is small ({gap7:.3f}) but the UAR gap is {gapuar7:.3f}: Qwen-trained models buy accuracy by predicting <i>neutral</i>. At twelve classes the limitation is structural, because five human emotions have no Qwen counterpart. We attribute the gap to (i) Qwen's majority-class bias, (ii) the mismatch between Qwen's seven labels and the twelve human categories, and (iii) the fact that Qwen sees the same transcript but not the audio, speaker or episode context. Noise correction is principled, but in this setting it over-corrects; a calibrated or softer correction is needed before it can create information that the noisy labels never contained.</p>
<p><b>Limitations.</b> The corpus comes from a single programme, so genre and speaker diversity are limited; genre is episode-level; fear and disgust have only a few hundred clips; <i>Fitness</i> occurs in one clip and no episode, so it has zero support, and <i>Food</i> is outside the 13-genre label space. The NumPy MLP is a faithful but slower substitute for PyTorch. Finally, our splits hold out episodes rather than whole programmes, so a stricter cross-show evaluation remains future work.</p>

<h2>VII. Application and Reproducibility</h2>
<p>The Streamlit app accepts a CSV with <i>start_s</i> and <i>transcript</i>, predicts one of 12 emotions per clip with confidence, shows a 5-minute trend chart and a per-clip timeline, and exports the predictions as CSV. The E5 encoder is cached per session and inference is batched with a progress bar; a 150-clip episode completes in well under two minutes on CPU. The app, model card, demo episode and every script are in the repository. The notebook reproduces all tables and figures from cached artefacts in under a minute, and the full pipeline (data preparation, embeddings, training, evaluation) takes about five hours on an 8-core CPU.</p>

<h2>VIII. Conclusion</h2>
<p>We built a complete, reproducible emotion-analytics pipeline for Urdu podcasts. Multilingual E5 gives the strongest fine-grained emotion model, while a domain-trained Word2Vec remains competitive and is sometimes better for genre; genre is best handled at episode level, and emotions vary systematically across genres and over episode time. Most importantly, Qwen labels are not a drop-in replacement for human labels: they are biased toward neutral, agree poorly with annotators, and produce weaker models, especially for the five emotions they cannot represent. At coarse granularity they are usable but still under-predict minority emotions; forward correction raises UAR but destroys neutral F1, so it does not close the gap. When annotation budgets are limited, a small human-labelled set should be preferred for fine-grained affect, and LLM labels should be treated as noisy auxiliary supervision rather than ground truth.</p>

<h2>References</h2>
<div class="refs">
<p>[1] A. Conneau et al., &ldquo;Unsupervised cross-lingual representation learning at scale,&rdquo; in <i>Proc. ACL</i>, 2020.</p>
<p>[2] L. Wang et al., &ldquo;Multilingual E5 text embeddings: A technical report,&rdquo; <i>arXiv:2402.05672</i>, 2024.</p>
<p>[3] G. Patrini et al., &ldquo;Making deep neural networks robust to label noise: A loss correction approach,&rdquo; in <i>Proc. CVPR</i>, 2017.</p>
<p>[4] T. Liu et al., &ldquo;Classification with noisy labels by importance reweighting,&rdquo; <i>IEEE TPAMI</i>, vol. 38, no. 3, 2016.</p>
<p>[5] S. Poria et al., &ldquo;Emotion recognition in conversation: Research challenges, datasets, and recent advances,&rdquo; <i>IEEE Access</i>, vol. 7, 2019.</p>
<p>[6] A. Zadeh et al., &ldquo;Multimodal language analysis in the wild,&rdquo; in <i>Proc. ACL</i>, 2018.</p>
</div>

</div></body></html>"""

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    print("wrote", OUT_HTML)

    if os.path.exists(EDGE):
        cmd = [EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
               f"--print-to-pdf={OUT_PDF}", "file:///" + OUT_HTML.replace("\\", "/")]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        print("edge rc", r.returncode, r.stderr[-400:])
        print("pdf exists", os.path.exists(OUT_PDF), os.path.getsize(OUT_PDF) if os.path.exists(OUT_PDF) else 0)
    else:
        print("Edge not found")


if __name__ == "__main__":
    build()

