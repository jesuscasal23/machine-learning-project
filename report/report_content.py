"""Report text for module_summary (shared by the Word and PDF renderers)."""

C = lambda name: f"<font face='Courier'>{name}</font>"

# ---------- Overview ----------
P("Overview", "h1")
P("This project builds a machine learning model that predicts, before a sales call is made, whether a bank client "
  "will agree to open a term deposit. It is a <b>supervised learning</b> task, specifically <b>binary "
  "classification</b>: each client is labelled yes or no. The data is the <i>Bank Marketing</i> dataset (with "
  "social and economic context) from the UCI Machine Learning Repository (Moro, Rita, &amp; Cortez, 2014), "
  "https://archive.ics.uci.edu/dataset/222/bank+marketing. After comparing a baseline, a logistic regression and a "
  "random forest, a tuned random forest was chosen, and it was evaluated on a held-out test set and with extra checks "
  "for age-group differences and for performance on later time periods.")

# ---------- Dataset Description ----------
P("Dataset Description", "h1")
P("The dataset records telemarketing calls that a Portuguese retail bank made between May 2008 and November 2010 to "
  "sell term deposits. It was collected and first analysed by Moro, Cortez, and Rita (2014); the public file is a reduced "
  "version of their data, with fewer attributes for privacy reasons. The file " + C("bank-additional-full.csv") +
  " has 41,188 rows (one per call, ordered by date) and 21 columns: 20 input features and the target " + C("y") +
  " (did the client subscribe?). The features describe the client (for example " + C("age") + ", " + C("job") +
  ", " + C("education") + ", existing loans), the current contact (" + C("contact") + " channel, " + C("month") +
  ", " + C("day_of_week") + ", number of calls in this campaign), earlier campaigns (" + C("pdays") + ", " +
  C("previous") + ", " + C("poutcome") + "), and five national economic indicators such as the three-month "
  "Euribor interest rate (" + C("euribor3m") + ") and the number of employees in the economy (" +
  C("nr.employed") + "). Only 11.3% of calls ended in a subscription, so the target is strongly imbalanced, and "
  "the share of successful calls rises sharply over time, from under 5% in the earliest 30% of calls to 46% in the latest "
  "tenth of the file (Figure 1).")
figure("fig1_target_balance_and_time.png", 1, "Class Balance of the Target and Share of Subscriptions Over Time", 6.3)

# ---------- Modeling Approach ----------
P("Modeling Approach", "h1")
P("<b>Data preparation.</b> The notebook removed 12 exact duplicate rows, leaving 41,176 calls. The " + C("duration") +
  " column (call length) was dropped. It is strongly linked to the outcome but is only known after the call has "
  "ended, so the dataset authors advise against using it in a realistic model (Moro, Cortez, &amp; Rita, 2014). Using it would "
  "be <i>data leakage</i>: information that would not be available at prediction time entering the model and "
  "making it look better than it can be in practice (scikit-learn developers, n.d.). The " + C("pdays") +
  " column uses 999 as a code for \"never contacted before\" in 96.3% of rows, so it was replaced by a 0/1 flag, " +
  C("previously_contacted") + ". Missing values in six categorical columns are coded as \"unknown\" (20.9% of "
  "rows in " + C("default") + ", under 5% elsewhere); they were kept as their own category rather than deleted, "
  "because deleting them would remove about a quarter of the data and the fact that information is missing may "
  "itself carry signal. Categorical columns were one-hot encoded (62 model inputs in total) and numeric columns "
  "were standardised.")
P("The data was split once into 80% training and 20% test data, stratified so that both parts keep the 11.3% "
  "subscription rate. All preprocessing steps were placed inside a scikit-learn " + C("Pipeline") + ", so the "
  "encoder and scaler learn only from the training rows, including within each cross-validation fold. The "
  "scikit-learn documentation recommends pipelines for exactly this reason, as a guard against leaking test data "
  "into preprocessing (scikit-learn developers, n.d.).")
P("<b>Model selection.</b> Three models were compared with 5-fold stratified cross-validation on the training set: "
  "a majority-class baseline, a logistic regression, and a random forest. A random forest combines many decision "
  "trees, each grown on a random sample of the data with a random subset of features considered at each split, and "
  "averages their votes. This lets it capture non-linear effects and interactions, and Breiman (2001) showed "
  "that the error of such a forest settles to a limit as more trees are added, so adding trees does not cause "
  "overfitting. Here this matters because the effect of a feature such as the "
  "month or the interest rate need not be linear. Both real models used balanced class weights so that the rare "
  "\"yes\" class carried equal total weight in training. The random forest scored slightly higher and was then tuned "
  "with a small grid search over leaf size and the share of features tried at each split. The best settings were "
  "a minimum of 20 clients per leaf and 30% of features per split. Logistic regression was kept as a simpler "
  "reference model.")
P("<b>Evaluation metrics.</b> Accuracy is misleading here: a model that always predicts \"no\" is 88.7% accurate "
  "but useless. The main metrics were therefore (a) ROC-AUC, which measures how well the model ranks subscribers "
  "above non-subscribers, and (b) average precision, the area under the precision-recall curve. Saito and "
  "Rehmsmeier (2015) show that ROC plots can make a classifier look more reliable than it is on imbalanced data, "
  "because the large number of negatives keeps the false-positive rate low, while precision-recall plots show "
  "directly how many positive predictions are correct. Because a model's chance-level average precision equals the "
  "share of positives, it is always compared with that baseline. For the final yes/no decisions, the cut-off "
  "probability was chosen on out-of-fold predictions from the training data by maximising the F1-score (the "
  "balance of precision and recall), so the test set was not used for any choice. Precision, recall, F1 and a "
  "confusion matrix are reported at that threshold. A ranking table (share of subscribers reached when calling the "
  "top 10%, 20%, 30% and 50% of clients) translates the results into the way a call centre would use the model, "
  "in line with the lift-based evaluation that Moro, Cortez, and Rita (2014) used for this problem.")
P("<b>Assumptions.</b> The random forest makes no assumption about the shape of the relationship between features "
  "and outcome, and scaling does not affect it. The evaluation, however, rests on two assumptions. First, that "
  "calls are independent of each other, although the same client may appear more than once. Second, that the test "
  "set comes from the same conditions as the training set. A random split meets the second assumption by design, "
  "but future campaigns may not, so a time-ordered check was added (see Limitations and Potential Bias).")

# ---------- Results ----------
P("Results", "h1")
P("In cross-validation, logistic regression reached ROC-AUC 0.791 and average precision 0.447; the untuned random "
  "forest reached 0.796 and 0.466. Both were far above the baseline (0.500 and 0.113). Table 1 shows the results on "
  "the held-out test set. The tuned random forest achieved ROC-AUC 0.811 and average precision 0.493, close to its "
  "cross-validation scores, which indicates it did not overfit the training data. At the chosen threshold of "
  "0.64 it found 61.3% of all subscribers (recall) and 46.8% of the clients it flagged actually subscribed "
  "(precision). The default threshold of 0.5 would have found slightly more subscribers but with clearly lower "
  "precision (0.399). The random forest beat logistic regression on every metric, but never by more than about five percentage points.")
table(1, "Test-Set Performance of the Tuned Random Forest and Comparison Models", [
    ["Model", "ROC-AUC", "Avg. precision", "Precision", "Recall", "F1", "Accuracy"],
    ["Random forest (threshold 0.64)", "0.811", "0.493", "0.468", "0.613", "0.531", "0.878"],
    ["Random forest (threshold 0.50)", "0.811", "0.493", "0.399", "0.648", "0.494", "0.851"],
    ["Logistic regression (0.67)", "0.800", "0.446", "0.459", "0.561", "0.505", "0.876"],
    ["Baseline (always \"no\")", "0.500", "0.113", "0.000", "0.000", "0.000", "0.887"],
], "From modeling.ipynb, Section 5. Test set: 8,236 calls, 928 of them subscriptions. Thresholds were chosen on "
   "training data only.", [1.85, 0.7, 0.95, 0.85, 0.65, 0.55, 0.85])
P("Figure 2 shows the confusion matrix and both curves. Of 8,236 test clients, the model flagged 1,215: 569 were "
  "real subscribers and 646 were not, and 359 subscribers were missed. The precision-recall curve shows that "
  "precision is around 0.8 for the clients the model is most confident about and falls as more clients are "
  "flagged, and that the random forest sits above logistic regression along most of the curve. On the ROC curve the "
  "two models are almost identical, which illustrates the point made by Saito and Rehmsmeier (2015).")
figure("fig2_confusion_roc_pr.png", 2, "Confusion Matrix, ROC Curve and Precision-Recall Curve on the Test Set", 6.5)
P("Ranked by the model, the top 10% of test clients contained 46.7% of all subscribers, and 52.6% of those calls "
  "were successes, 4.7 times the 11.3% rate of random calling. The top 20% reached 66.6% of subscribers and the top "
  "half 83.6%. Moro, Cortez, and Rita (2014) reported reaching 79% of subscribers with half of the clients, but they used "
  "more features and a time-ordered test, so the two figures are not directly comparable.")
P("Permutation importance (Figure 3) shows that the model relies most on the economic indicators, the number of "
  "employees (" + C("nr.employed") + ") and the Euribor rate (" + C("euribor3m") + "), followed by whether the client "
  "was contacted in an earlier campaign and the contact channel. Personal details such as job and education "
  "matter much less.")
figure("fig3_permutation_importance.png", 3, "Top 10 Features by Permutation Importance on the Test Set", 5.2)
P("Two further checks qualify these results. When the test set was split by age, ranking quality was highest for "
  "clients aged 17 to 29 (ROC-AUC 0.847) and lowest for clients aged 60 and over (0.734). The model flagged 82.3% "
  "of the older group as likely subscribers, while 40.9% actually subscribed, and it found only 52.8% of "
  "subscribers aged 30 to 59. When the model was trained on the earliest 80% of calls and tested on the latest "
  "20%, ROC-AUC fell from 0.811 to 0.715 and recall from 0.613 to 0.331. Average precision stayed similar (0.505), "
  "but the subscription rate in that later period was 30.8% instead of 6.4%, so the gain over random calling was "
  "much smaller.")

# ---------- Non-technical ----------
P("Interpretation for a Non-Technical Audience", "h1")
P("Only about one call in nine led to a sale. The model gives every client a score for how likely they are to say "
  "yes, so the bank can call the most promising clients first. In the test, if the bank called only the top tenth "
  "of its list, about half of those calls would succeed, instead of about one in nine, and it would already reach "
  "almost half of all the clients who would buy. That could save a lot of calls and annoy fewer uninterested "
  "clients.")
P("The model is useful but far from perfect. When it says \"yes\", it is right a bit less than half the time, and "
  "it misses about four in ten of the people who would have said yes. The high \"accuracy\" of 88% sounds "
  "impressive, but guessing \"no\" for everyone scores even higher, so that number should not be used to judge "
  "it. There are also two warnings. First, the model learned more from the state of the economy at the time of "
  "the call (interest rates, employment) than from the clients themselves, and when it was tested on later months "
  "than it had seen, it did clearly worse. It would need regular retraining on recent data. Second, it is much "
  "more eager to call older clients than their real buying rate justifies, so it should support the call "
  "centre's decisions rather than make them on its own.")

# ---------- Limitations ----------
P("Limitations and Potential Bias", "h1")
P("<b>Time dependence and optimistic estimates.</b> The main limitation is that the random split lets the model "
  "train and test on calls from the same months. The most important features are national economic indicators "
  "that are identical for everyone called in the same period, so the model partly learns <i>when</i> a call was "
  "made. The time-ordered check shows the cost: on later calls ROC-AUC dropped to 0.715 and the threshold chosen "
  "on earlier data became far too strict. Mehrabi et al. (2021) describe this kind of problem as temporal bias, "
  "where patterns in data change over time. The random-split scores should therefore be read as an upper bound. "
  "Moro, Cortez, and Rita (2014) likewise tested their models on the most recent data rather than on a random sample. A deployed version should be "
  "validated on the most recent period and retrained regularly.")
P("<b>Age-related bias.</b> Age is a personal attribute, and the model treats age groups very differently: it "
  "over-predicts subscriptions for clients aged 60 and over (82.3% flagged vs. 40.9% actual) and ranks them least "
  "well. Older clients did subscribe more often in this data, but the model turns that pattern into a much "
  "stronger rule. If used to decide who is called, it would contact older clients far more often, which raises "
  "fairness concerns, for example around pushing financial products on older people. It would also skip many "
  "interested middle-aged clients. Mehrabi et al. (2021) note that algorithms can amplify biases that already "
  "exist in data, and they describe fairness definitions such as <i>equal opportunity</i>, which asks that people "
  "who belong to the positive class have the same chance of being flagged in every group, that is, equal recall. "
  "By that measure the model is clearly unequal: recall was 0.977 for clients aged 60 and over, 0.762 for 17 to 29 "
  "and 0.528 for 30 to 59. The step taken here was to measure performance separately for each age group. Proposed next steps are to set group-specific "
  "thresholds or recalibrate probabilities, to test whether the model performs acceptably without " + C("age") +
  " as an input, and to keep a human decision in the loop. The 60-and-over test group is small (215 clients), so these "
  "estimates are themselves uncertain.")
P("<b>Data constraints.</b> The data comes from one bank in one country during the financial crisis, with fewer "
  "features than the original study for privacy reasons (Moro, Cortez, &amp; Rita, 2014), so the model may not transfer to "
  "other banks or periods. Missing values coded as \"unknown\" were kept as a category, which assumes they mean the "
  "same thing in future data. Finally, the model predicts who subscribes, not who benefits from a term deposit, so "
  "a high score is not evidence that the product is right for that client.")

# ---------- References ----------
page_break()
P("References", "h1")
for r in [
    "Breiman, L. (2001). Random forests. <i>Machine Learning, 45</i>(1), 5–32. "
    "https://doi.org/10.1023/A:1010933404324",
    "Mehrabi, N., Morstatter, F., Saxena, N., Lerman, K., &amp; Galstyan, A. (2021). A survey on bias and fairness "
    "in machine learning. <i>ACM Computing Surveys, 54</i>(6), Article 115. https://doi.org/10.1145/3457607",
    "Moro, S., Cortez, P., &amp; Rita, P. (2014). A data-driven approach to predict the success of bank "
    "telemarketing. <i>Decision Support Systems, 62</i>, 22–31. https://doi.org/10.1016/j.dss.2014.03.001",
    "Moro, S., Rita, P., &amp; Cortez, P. (2014). <i>Bank marketing</i> [Data set]. UCI Machine Learning "
    "Repository. https://doi.org/10.24432/C5K306",
    "Saito, T., &amp; Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when "
    "evaluating binary classifiers on imbalanced datasets. <i>PLOS ONE, 10</i>(3), Article e0118432. "
    "https://doi.org/10.1371/journal.pone.0118432",
    "scikit-learn developers. (n.d.). <i>Common pitfalls and recommended practices</i> (Version 1.10). Retrieved "
    "December 19, 2026, from https://scikit-learn.org/stable/common_pitfalls.html",
]:
    P(r, "ref")
