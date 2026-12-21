"""Report text for module_summary (shared by the Word and PDF renderers)."""

C = lambda name: f"<font face='Courier'>{name}</font>"

# ---------- Overview ----------
P("Overview", "h1")
P("In this project I build a machine learning model that predicts, before the sales call is made, whether a bank client "
  "will agree to open a term deposit. A term deposit is a savings product: the client leaves money with the bank for a "
  "fixed period, for example one year, and gets it back with interest at an agreed rate, but usually cannot take it out "
  "early or may have to pay a penalty for doing so (Banco de España, n.d.). Predicting who will subscribe is a "
  "<b>supervised learning</b> task, because the model learns from past calls whose outcome is already known, and more "
  "specifically a <b>binary classification</b> task, because the answer is either yes or no. Using the <i>Bank "
  "Marketing</i> dataset (with social and economic context) from the UCI Machine Learning Repository (Moro, Rita, &amp; "
  "Cortez, 2014), https://archive.ics.uci.edu/dataset/222/bank+marketing, I compared a baseline, a logistic regression "
  "and a random forest, and chose a tuned random forest, which I then tested on unseen calls, on different age groups "
  "and on later time periods.")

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
  "(Figure 1). The share of successful calls also rises sharply over time, from under 5% in the first calls (May to "
  "July 2008) to 46% in the last tenth of the calls (July 2009 to November 2010) (Figure 2).")

# ---------- Exploring the Data ----------
P("Exploring the Data", "h1")
P("Two patterns in the data matter for the model: few clients say \"yes\", and the share of \"yes\" changes over time.")
figure("fig1_target_classes.png", 1, "Class Balance of the Target", 3.6)
P("Figure 1 shows that 36,548 calls (88.7%) ended with \"no\" and 4,640 (11.3%) with \"yes\". A model that always "
  "says \"no\" would therefore already be 88.7% accurate.")
figure("fig2_share_yes_over_time.png", 2, "Share of Calls Ending in \"Yes\" Over Time", 5.8)
P("In Figure 2, the calls are sorted by date and split into ten groups of about 4,100 calls. Each point is the share "
  "of \"yes\" in one group, and the label below it gives the months the group covers. The file has no year column, so "
  "the year was counted from the order of the months. Fewer calls were made later, so the last group covers more than "
  "a year. Later calls were far more likely to succeed, which is why the model is also tested on the latest calls.")

# ---------- Modeling Approach ----------
P("Modeling Approach", "h1")
P("<b>Data preparation.</b> Before any model could be trained, the data needed five preparation steps: "
  "removing duplicate rows, removing a column that would let the model cheat, recoding special and missing "
  "values, turning every column into numbers a model can use, and setting aside a test set. First, the notebook "
  "removed 12 exact duplicate rows, which left 41,176 calls. Next, I dropped the " + C("duration") + " column, which "
  "holds the call length. It is strongly linked to the outcome but only known after the call, so the dataset authors "
  "advise against using it in a realistic model (Moro, Cortez, &amp; Rita, 2014). Using it would be <i>data "
  "leakage</i>: information that is not available at prediction time makes the model look better than it can be in "
  "practice (scikit-learn developers, n.d.).")
P("The " + C("pdays") + " column gives the days since the last contact in an earlier campaign, but it is 999 in "
  "96.3% of rows. The documentation says this code means \"never contacted before\", yet 4,110 of these rows do "
  "show earlier contacts in the " + C("previous") + " column. So the code only shows that no number of days was "
  "recorded, and I replaced the column with a 0/1 flag, " + C("previously_contacted") + ", which is 1 when a number "
  "is given (1,515 rows).")
P("Six categorical columns mark missing values as \"unknown\" "
  "(20.9% of rows in " + C("default") + ", under 5% elsewhere). I kept \"unknown\" as its own category, because "
  "deleting those rows would remove about a quarter of the data. Categorical columns were then one-hot encoded (62 "
  "model inputs in total), and numeric columns were standardised.")
P("Finally, I split the data into 80% training and 20% test data, keeping the 11.3% subscription rate in both parts. "
  "All preprocessing sits inside a scikit-learn " + C("Pipeline") + ", so it learns only from the training rows and no "
  "test data leaks into it (scikit-learn developers, n.d.).")
P("<b>Model selection.</b> I compared three models with 5-fold stratified cross-validation on the training set: "
  "a majority-class baseline, a logistic regression, and a random forest. A random forest averages the votes of many "
  "decision trees, each grown on a random sample of the data and features. I selected it because it can capture "
  "non-linear effects, such as those of the month or the interest rate, and because adding more trees does not cause "
  "overfitting (Breiman, 2001). It also scored slightly higher than logistic regression, which I kept as a simpler "
  "reference model.")
P("Both real models used balanced class weights, so the rare \"yes\" class carried equal total weight in training. I "
  "then tuned the random forest with a small grid search. The best settings were a minimum of 20 clients per leaf and "
  "30% of features tried at each split.")
P("<b>Evaluation metrics.</b> Accuracy is misleading here, because a model that always predicts \"no\" is 88.7% "
  "accurate but useless. So the main metrics were (a) ROC-AUC, which measures how well the model ranks subscribers "
  "above non-subscribers, and (b) average precision, the area under the precision-recall curve. ROC plots can make a "
  "classifier look more reliable than it is on imbalanced data, while precision-recall plots show directly how many "
  "positive predictions are correct (Saito &amp; Rehmsmeier, 2015). A model that guesses at random gets an average "
  "precision equal to the share of positives, so I compare it with that baseline.")
P("For the final yes/no decisions, I chose the cut-off probability that gave the best F1-score (the balance of "
  "precision and recall) on the training data, so the test set was not used for any choice. I also report the share of "
  "subscribers reached when calling only the highest-ranked clients. This is how a call centre would use the model, "
  "and it is in line with the evaluation by Moro, Cortez, and Rita (2014).")
P("<b>Assumptions.</b> The random forest makes no assumption about the shape of the relationship between features "
  "and outcome. The evaluation, however, assumes that calls are independent of each other, although the same client "
  "may appear more than once. It also assumes that the test set comes from the same conditions as the training set. "
  "Future campaigns may not, so I added a time-ordered check (see Limitations and Potential Bias).")

# ---------- Results ----------
P("Results", "h1")
P("The main question of this project is: Can we tell, before the call, which clients are likely to say yes? The short "
  "answer is yes, much better than by guessing, but not perfectly, and less well on later calls. The seven questions "
  "below go through this step by step.")
P("Which model ranks clients best?", "h2")
P("The tuned random forest ranks clients best, but only by a small margin. In cross-validation, logistic regression reached ROC-AUC 0.791 and average precision 0.447. The untuned random "
  "forest reached 0.796 and 0.466. Both were far above the baseline (0.500 and 0.113). Table 1 shows the results on "
  "the held-out test set. The tuned random forest achieved ROC-AUC 0.811 and average precision 0.493. Its "
  "average precision is close to the 0.468 it reached in cross-validation, which indicates it did not overfit the "
  "training data. The random forest beat logistic regression on every metric in Table 1. But it never did so by more "
  "than about five percentage points.")
table(1, "Test-Set Performance of the Tuned Random Forest and Comparison Models", [
    ["Model", "ROC-AUC", "Avg. precision", "Precision", "Recall", "F1", "Accuracy"],
    ["Random forest (threshold 0.64)", "0.811", "0.493", "0.468", "0.613", "0.531", "0.878"],
    ["Random forest (threshold 0.50)", "0.811", "0.493", "0.399", "0.648", "0.494", "0.851"],
    ["Logistic regression (0.67)", "0.800", "0.446", "0.459", "0.561", "0.505", "0.876"],
    ["Baseline (always \"no\")", "0.500", "0.113", "0.000", "0.000", "0.000", "0.887"],
], "From modeling.ipynb, Section 5. Test set: 8,236 calls, 928 of them subscriptions. Thresholds were chosen on "
   "training data only.", [1.85, 0.7, 0.95, 0.85, 0.65, 0.55, 0.85])
P("How many subscribers does the model find, and how many calls are wasted?", "h2")
P("The model finds about six in ten subscribers, and a little more than half of the calls it suggests are wasted. At "
  "the chosen threshold of 0.64, it found 61.3% of all subscribers (recall). Of the clients it flagged, 46.8% "
  "actually subscribed (precision). The default threshold of 0.5 would have found slightly more subscribers, but "
  "with clearly lower precision (0.399).")
figure("fig3_confusion_matrix.png", 3, "Confusion Matrix of the Tuned Random Forest on the Test Set", 4.2)
P("Figure 3 shows the confusion matrix at the chosen threshold of 0.64. Of 8,236 test clients, the model flagged "
  "1,215. Of these, 569 were real subscribers and 646 were not. Another 359 subscribers were missed. Of the 7,308 "
  "clients who did not subscribe, the model correctly left 6,662 (91.2%) off the list.")
P("Is it better than guessing or always saying \"No\"?", "h2")
P("Yes. The model is far better than guessing, and unlike a model that always says \"no\", it actually finds "
  "subscribers. Figures 4 and 5 show this in two ways.")
figure("fig4_roc_curve.png", 4, "ROC Curve of the Random Forest and Logistic Regression on the Test Set", 5.0)
P("Figure 4 shows the ROC curves of both models. A ROC curve compares the share of subscribers a model finds with the "
  "share of false alarms it raises. The two curves lie almost on top of each other, with an area under the curve of "
  "0.811 for the random forest and 0.800 for logistic regression. Both are far above the dashed diagonal line, which "
  "is what a model that guesses at random would get.")
P("The two marked points show actual yes/no decisions. A model that always says \"no\" sits in the bottom-left corner: "
  "it raises no false alarms, but it also finds none of the 928 subscribers. At its chosen threshold, the random "
  "forest finds 61.3% of them and wrongly flags 8.8% of the clients who did not subscribe. Always saying \"no\" is "
  "still slightly more accurate (88.7% against 87.8%), which shows why accuracy alone says little here.")
figure("fig5_precision_recall_curve.png", 5, "Precision-Recall Curve of the Random Forest and Logistic Regression on "
       "the Test Set", 5.0)
P("Figure 5 shows the precision-recall curves, and here the difference is easier to see. Precision is around 0.8 for "
  "the clients the model is most confident about, and it falls as more clients are flagged. The random forest sits "
  "above logistic regression along most of the curve (average precision 0.493 against 0.446), and both are far above "
  "the 11.3% that random calling would reach. So the precision-recall curve shows a gap that the ROC curve hides, "
  "which is the point made by Saito and Rehmsmeier (2015).")
P("How much would it help the call centre?", "h2")
P("It would help a lot: by calling only the top 10% of clients, the call centre would reach almost half of all "
  "subscribers. To measure this, I ranked the test clients by the model's score. The top 10% contained 46.7% of all subscribers. Of those "
  "calls, 52.6% were successes. That is 4.7 times the 11.3% rate of random calling. The top 20% reached 66.6% of "
  "subscribers, and the top half reached 83.6%. Moro, Cortez, and Rita (2014) reported reaching 79% of subscribers "
  "with half of the clients. But they used more features and a time-ordered test, so the two figures are not "
  "directly comparable.")
P("What does the model rely on most?", "h2")
P("The model relies most on the state of the economy, and much less on personal details.")
figure("fig6_permutation_importance.png", 6, "Top 10 Features by Permutation Importance on the Test Set", 5.2)
P("Figure 6 shows the permutation importance of each feature (Breiman, 2001), which is how much the model's average "
  "precision drops when that feature is shuffled. At the top are the economic indicators: "
  "the number of employees (" + C("nr.employed") + ") and the Euribor rate (" + C("euribor3m") + "). Next come "
  "the " + C("previously_contacted") + " flag and the contact channel. The flag mostly marks clients who had already "
  "said \"yes\" in an earlier campaign (1,373 of 1,515 rows). Personal details such as job and education matter much "
  "less.")
P("Does it work equally well for all age groups?", "h2")
P("No, it works clearly better for some age groups than for others. To check this, I split the test set by age. "
  "Ranking quality was highest "
  "for clients aged 17 to 29 (ROC-AUC 0.847) and lowest for clients aged 60 and over (0.734). The model flagged "
  "82.3% of the older group as likely subscribers, while 40.9% actually subscribed. It also found only 52.8% of "
  "subscribers aged 30 to 59.")
P("Does it still work on later calls?", "h2")
P("Only partly. It still ranks clients better than guessing, but clearly less well than before. For this check, I "
  "trained the model on the earliest 80% of calls and tested it on the latest 20%. Here ROC-AUC "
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
  "train and test on calls from the same months. The most important features are national economic indicators, which "
  "are identical for everyone called in the same period, so the model partly learns <i>when</i> a call was made. On "
  "later calls, ROC-AUC dropped to 0.715, and the threshold chosen on earlier data became far too strict. Mehrabi et "
  "al. (2021) describe this kind of problem as temporal bias, where patterns in data change over time. The "
  "random-split scores are therefore probably too optimistic, and a deployed version should be tested on the most recent "
  "calls and retrained regularly.")
P("<b>Age-Related Bias.</b> The model treats age groups very differently. It over-predicts subscriptions for clients "
  "aged 60 and over (82.3% flagged vs. 40.9% actual), and it ranks them least well. Older clients did subscribe more "
  "often in this data, but the model turns that pattern into a much stronger rule. In use, it would push a financial "
  "product mostly on older people and skip many interested middle-aged clients.")
P("One fairness definition, <i>equal opportunity</i>, asks for the same recall in every group (Mehrabi et al., 2021). "
  "By that measure the model is clearly unequal: recall was 0.977 for clients aged 60 and over, 0.762 for 17 to 29 and "
  "0.528 for 30 to 59. The step taken here was to measure performance separately for each age group. The next steps "
  "would be to set thresholds per group, to test the model without " + C("age") + " as an input, and to keep a human "
  "decision in the loop. The 60-and-over test group is small (215 clients), so its estimates are uncertain.")
P("<b>Data constraints.</b> The data comes from one bank in one country during the financial crisis, and it has fewer "
  "features than the original study (Moro, Cortez, &amp; Rita, 2014). So the model may not transfer to other banks or "
  "periods. It also predicts who subscribes, not who benefits from a term deposit, so a high score is not evidence "
  "that the product is right for that client.")

# ---------- References ----------
page_break()
P("References", "h1")
for r in [
    "Banco de España. (n.d.). <i>Basic features</i> [Time deposits]. Cliente Bancario. Retrieved December 21, 2026, from "
    "https://clientebancario.bde.es/pcb/en/menu-horizontal/productosservici/cuentasdepositos/depositosplazo/"
    "guia-textual/conceptocaracter",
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
