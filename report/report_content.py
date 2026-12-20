"""Report text for module_summary (shared by the Word and PDF renderers)."""

C = lambda name: f"<font face='Courier'>{name}</font>"

# ---------- Overview ----------
P("Overview", "h1")
P("In this project I build a machine learning model that predicts whether a bank client will agree to open a term "
  "deposit, before the sales call is made. It is a <b>supervised learning</b> task, and more specifically a "
  "<b>binary classification</b> task: each client is labelled yes or no. The data is the <i>Bank Marketing</i> "
  "dataset (with social and economic context) from the UCI Machine Learning Repository (Moro, Rita, &amp; Cortez, "
  "2014), https://archive.ics.uci.edu/dataset/222/bank+marketing. I compared a baseline, a logistic regression and "
  "a random forest, chose a tuned random forest, and then evaluated it on a held-out test set, with extra checks for "
  "differences between age groups and for performance on later time periods.")

# ---------- Dataset Description ----------
P("Dataset Description", "h1")
P("The dataset records telemarketing calls that a Portuguese retail bank made between May 2008 and November 2010 to "
  "sell term deposits. It was collected and first analysed by Moro, Cortez, and Rita (2014), and the public file is "
  "a reduced version of their data, with fewer attributes for privacy reasons. The file " + C("bank-additional-full.csv") +
  " has 41,188 rows (one per call, ordered by date) and 21 columns: 20 input features plus the target " + C("y") +
  " (did the client subscribe?). The features describe the client (for example " + C("age") + ", " + C("job") +
  ", " + C("education") + ", existing loans), the current contact (" + C("contact") + " channel, " + C("month") +
  ", " + C("day_of_week") + ", number of calls in this campaign), earlier campaigns (" + C("pdays") + ", " +
  C("previous") + ", " + C("poutcome") + "), and five national economic indicators, such as the three-month "
  "Euribor interest rate (" + C("euribor3m") + ") and the number of employees in the economy (" +
  C("nr.employed") + "). Only 11.3% of calls ended in a subscription, which makes the target strongly imbalanced "
  "(Figure 1). The share of successful calls also rises sharply over time, from under 5% in the earliest 30% of "
  "calls to 46% in the latest tenth of the file (Figure 2).")
figure("fig1_target_classes.png", 1, "Class Balance of the Target", 4.2,
       "Produced in modeling.ipynb. 36,548 calls (88.7%) ended with \"no\" and 4,640 (11.3%) with \"yes\". A model "
       "that always says \"no\" is therefore already 88.7% accurate, which is why accuracy is not used to compare the "
       "models.")
figure("fig2_share_yes_over_time.png", 2, "Share of Subscriptions by Position in the File (Time Order)", 4.8,
       "Produced in modeling.ipynb. The file is ordered by date, so each point is one tenth of the calls, from the "
       "earliest (May 2008) to the latest (November 2010). The rate stays between 5.5% and 6.6% in the middle 30% of "
       "the calls, rises to between 10.2% and 15.7% in the next 30%, and jumps to 45.9% in the last tenth.")

# ---------- Modeling Approach ----------
P("Modeling Approach", "h1")
P("<b>Data preparation.</b> The notebook first removed 12 exact duplicate rows. That left 41,176 calls. Next, I "
  "dropped the " + C("duration") + " column, which holds the call length. It is strongly linked to the outcome. "
  "But it is only known after the call has ended, so the dataset authors advise against using it in a realistic "
  "model (Moro, Cortez, &amp; Rita, 2014). Using it would be <i>data leakage</i>. That means information that would "
  "not be available at prediction time enters the model and makes it look better than it can be in practice "
  "(scikit-learn developers, n.d.).")
P("The " + C("pdays") + " column uses 999 as a code for \"never contacted before\", and it does so in 96.3% of "
  "rows. So I replaced it with a 0/1 flag, " + C("previously_contacted") + ". Six categorical columns have missing "
  "values, coded as \"unknown\". This affects 20.9% of rows in " + C("default") + " and under 5% elsewhere. I kept "
  "\"unknown\" as its own category instead of deleting those rows. Deleting them would remove about a quarter of "
  "the data. Also, the fact that information is missing may itself carry signal. Finally, categorical columns were "
  "one-hot encoded (62 model inputs in total), and numeric columns were standardised.")
P("I split the data once into 80% training and 20% test data. The split was stratified, so both parts keep the "
  "11.3% subscription rate. All preprocessing steps sit inside a scikit-learn " + C("Pipeline") + ". This means the "
  "encoder and scaler learn only from the training rows, and the same holds within each cross-validation fold. The "
  "scikit-learn documentation recommends pipelines for exactly this reason. They guard against leaking test data "
  "into preprocessing (scikit-learn developers, n.d.).")
P("<b>Model selection.</b> I compared three models with 5-fold stratified cross-validation on the training set: "
  "a majority-class baseline, a logistic regression, and a random forest. A random forest combines many decision "
  "trees. Each tree is grown on a random sample of the data, and at each split it considers only a random subset "
  "of features. The forest then averages the votes of its trees. This lets it capture non-linear effects and "
  "interactions. Breiman (2001) also showed that the error of such a forest settles to a limit as more trees are "
  "added. So adding trees does not cause overfitting. This matters here because the effect of a feature such as "
  "the month or the interest rate need not be linear.")
P("Both real models used balanced class weights. That way, the rare \"yes\" class carried equal total weight in "
  "training. The random forest scored slightly higher. I then tuned it with a small grid search over leaf size and "
  "the share of features tried at each split. The best settings were a minimum of 20 clients per leaf and 30% of "
  "features per split. I kept logistic regression as a simpler reference model.")
P("<b>Evaluation metrics.</b> Accuracy is misleading here. A model that always predicts \"no\" is 88.7% accurate, "
  "but it is useless. So the main metrics were (a) ROC-AUC, which measures how well the model ranks subscribers "
  "above non-subscribers, and (b) average precision, the area under the precision-recall curve. Saito and "
  "Rehmsmeier (2015) show that ROC plots can make a classifier look more reliable than it is on imbalanced data. "
  "The reason is that the large number of negatives keeps the false-positive rate low. Precision-recall plots, on "
  "the other hand, show directly how many positive predictions are correct. A model that guesses at random gets an "
  "average precision equal to the share of positives. So I always compare it with that baseline.")
P("For the final yes/no decisions, the model needs a cut-off probability. I chose it on out-of-fold predictions "
  "from the training data by maximising the F1-score (the balance of precision and recall). This way the test set "
  "was not used for any choice. At that threshold I report precision, recall, F1 and a confusion matrix. I also "
  "report a ranking table: the share of subscribers reached when calling the top 10%, 20%, 30% and 50% of clients. "
  "This translates the results into the way a call centre would use the model. It is also in line with the "
  "lift-based evaluation that Moro, Cortez, and Rita (2014) used for this problem.")
P("<b>Assumptions.</b> The random forest makes no assumption about the shape of the relationship between features "
  "and outcome. Scaling does not affect it either. The evaluation, however, rests on two assumptions. First, calls "
  "are assumed to be independent of each other, although the same client may appear more than once. Second, the "
  "test set is assumed to come from the same conditions as the training set. A random split meets the second "
  "assumption by design. Future campaigns may not, so I added a time-ordered check (see Limitations and Potential "
  "Bias).")

# ---------- Results ----------
P("Results", "h1")
P("In cross-validation, logistic regression reached ROC-AUC 0.791 and average precision 0.447. The untuned random "
  "forest reached 0.796 and 0.466. Both were far above the baseline (0.500 and 0.113). Table 1 shows the results on "
  "the held-out test set. The tuned random forest achieved ROC-AUC 0.811 and average precision 0.493. Its "
  "average precision is close to the 0.468 it reached in cross-validation, which indicates it did not overfit the "
  "training data.")
table(1, "Test-Set Performance of the Tuned Random Forest and Comparison Models", [
    ["Model", "ROC-AUC", "Avg. precision", "Precision", "Recall", "F1", "Accuracy"],
    ["Random forest (threshold 0.64)", "0.811", "0.493", "0.468", "0.613", "0.531", "0.878"],
    ["Random forest (threshold 0.50)", "0.811", "0.493", "0.399", "0.648", "0.494", "0.851"],
    ["Logistic regression (0.67)", "0.800", "0.446", "0.459", "0.561", "0.505", "0.876"],
    ["Baseline (always \"no\")", "0.500", "0.113", "0.000", "0.000", "0.000", "0.887"],
], "From modeling.ipynb, Section 5. Test set: 8,236 calls, 928 of them subscriptions. Thresholds were chosen on "
   "training data only.", [1.85, 0.7, 0.95, 0.85, 0.65, 0.55, 0.85])
P("At the chosen threshold of 0.64, it found 61.3% of all subscribers (recall). Of the clients it flagged, 46.8% "
  "actually subscribed (precision). The default threshold of 0.5 would have found slightly more subscribers, but "
  "with clearly lower precision (0.399). The random forest beat logistic regression on every metric. But it never "
  "did so by more than about five percentage points.")
figure("fig3_confusion_matrix.png", 3, "Confusion Matrix of the Tuned Random Forest on the Test Set", 4.2)
P("Figure 3 shows the confusion matrix at the chosen threshold of 0.64. Of 8,236 test clients, the model flagged "
  "1,215. Of these, 569 were real subscribers and 646 were not. Another 359 subscribers were missed. Of the 7,308 "
  "clients who did not subscribe, the model correctly left 6,662 (91.2%) off the list.")
figure("fig4_roc_curve.png", 4, "ROC Curve of the Random Forest and Logistic Regression on the Test Set", 5.0)
P("Figure 4 shows the ROC curves of both models. The two curves lie almost on top of each other, with an area under "
  "the curve of 0.811 for the random forest and 0.800 for logistic regression. Both are far above the diagonal "
  "line, which is what a model that guesses at random would get.")
figure("fig5_precision_recall_curve.png", 5, "Precision-Recall Curve of the Random Forest and Logistic Regression on "
       "the Test Set", 5.0)
P("Figure 5 shows the precision-recall curves, and here the difference is easier to see. Precision is around 0.8 for "
  "the clients the model is most confident about, and it falls as more clients are flagged. The random forest sits "
  "above logistic regression along most of the curve (average precision 0.493 against 0.446), and both are far above "
  "the 11.3% that random calling would reach. So the precision-recall curve shows a gap that the ROC curve hides, "
  "which is the point made by Saito and Rehmsmeier (2015).")
P("I then ranked the test clients by the model's score. The top 10% contained 46.7% of all subscribers. Of those "
  "calls, 52.6% were successes. That is 4.7 times the 11.3% rate of random calling. The top 20% reached 66.6% of "
  "subscribers, and the top half reached 83.6%. Moro, Cortez, and Rita (2014) reported reaching 79% of subscribers "
  "with half of the clients. But they used more features and a time-ordered test, so the two figures are not "
  "directly comparable.")
figure("fig6_permutation_importance.png", 6, "Top 10 Features by Permutation Importance on the Test Set", 5.2)
P("Permutation importance (Breiman, 2001; Figure 6) shows what the model relies on most. At the top are the economic indicators: "
  "the number of employees (" + C("nr.employed") + ") and the Euribor rate (" + C("euribor3m") + "). Next come "
  "whether the client was contacted in an earlier campaign, and the contact channel. Personal details such as job "
  "and education matter much less.")
P("Two further checks qualify these results. The first one split the test set by age. Ranking quality was highest "
  "for clients aged 17 to 29 (ROC-AUC 0.847) and lowest for clients aged 60 and over (0.734). The model flagged "
  "82.3% of the older group as likely subscribers, while 40.9% actually subscribed. It also found only 52.8% of "
  "subscribers aged 30 to 59.")
P("The second check trained the model on the earliest 80% of calls and tested it on the latest 20%. Here ROC-AUC "
  "fell from 0.811 to 0.715, and recall fell from 0.613 to 0.331. Average precision stayed similar (0.505). "
  "However, the subscription rate in that later period was 30.8%, against 11.3% in the random test set (and 6.4% "
  "in the earlier calls the model was trained on). A model that guesses at random gets an average precision equal "
  "to that rate. So the gain over random calling was much smaller.")

# ---------- Non-technical ----------
P("Interpretation for a Non-Technical Audience", "h1")
P("Only about one call in nine led to a sale. The model gives every client a score for how likely they are to say "
  "yes. That way, the bank can call the most promising clients first. In the test, suppose the bank called only the "
  "top tenth of its list. Then about half of those calls would succeed, instead of about one in nine. The bank "
  "would also already reach almost half of all the clients who would buy. That could save a lot of calls and annoy "
  "fewer uninterested clients.")
P("The model is useful but far from perfect. When it says \"yes\", it is right a bit less than half the time. It "
  "also misses about four in ten of the people who would have said yes. The high \"accuracy\" of 88% sounds "
  "impressive. But guessing \"no\" for everyone scores even higher, so that number should not be used to judge it.")
P("There are also two warnings. First, the model learned more from the state of the economy at the time of the "
  "call (interest rates, employment) than from the clients themselves. When it was tested on later months than it "
  "had seen, it did clearly worse. It would need regular retraining on recent data. Second, it is much more eager "
  "to call older clients than their real buying rate justifies. So it should support the call centre's decisions "
  "rather than make them on its own.")

# ---------- Limitations ----------
P("Limitations and Potential Bias", "h1")
P("<b>Time dependence and optimistic estimates.</b> The main limitation is that the random split lets the model "
  "train and test on calls from the same months. The most important features are national economic indicators. "
  "These are identical for everyone called in the same period. So the model partly learns <i>when</i> a call was "
  "made. The time-ordered check shows the cost. On later calls, ROC-AUC dropped to 0.715, and the threshold chosen "
  "on earlier data became far too strict. Mehrabi et al. (2021) describe this kind of problem as temporal bias, "
  "where patterns in data change over time. The random-split scores should therefore be read as an upper bound. "
  "Moro, Cortez, and Rita (2014) likewise tested their models on the most recent data rather than on a random "
  "sample. A deployed version should be validated on the most recent period and retrained regularly.")
P("<b>Age-Related Bias.</b> Age is a personal attribute, and the model treats age groups very differently. It "
  "over-predicts subscriptions for clients aged 60 and over (82.3% flagged vs. 40.9% actual), and it ranks them "
  "least well. Older clients did subscribe more often in this data. But the model turns that pattern into a much "
  "stronger rule. If it were used to decide who is called, it would contact older clients far more often. That "
  "raises fairness concerns, for example around pushing financial products on older people. It would also skip "
  "many interested middle-aged clients.")
P("Mehrabi et al. (2021) note that algorithms can amplify biases that already exist in data. They also describe "
  "fairness definitions such as <i>equal opportunity</i>. This definition asks that people who belong to the "
  "positive class have the same chance of being flagged in every group, that is, equal recall. By that measure the "
  "model is clearly unequal. Recall was 0.977 for clients aged 60 and over, 0.762 for 17 to 29 and 0.528 for 30 to "
  "59. The step taken here was to measure performance separately for each age group. The proposed next steps are "
  "to set group-specific thresholds or recalibrate probabilities, to test whether the model performs acceptably "
  "without " + C("age") + " as an input, and to keep a human decision in the loop. The 60-and-over test group is "
  "small (215 clients), so these estimates are themselves uncertain.")
P("<b>Data constraints.</b> The data comes from one bank in one country during the financial crisis. It also has "
  "fewer features than the original study, for privacy reasons (Moro, Cortez, &amp; Rita, 2014). So the model may "
  "not transfer to other banks or periods. Missing values coded as \"unknown\" were kept as a category. This "
  "assumes they mean the same thing in future data. Finally, the model predicts who subscribes, not who benefits "
  "from a term deposit. So a high score is not evidence that the product is right for that client.")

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
