% Bahria University · BS (CS) · Artificial Intelligence
% AdMatch: Viva Preparation
% Likely questions with short answers
% Muhammad Huzaifa · Ammar Iftikhar · Syed Anoush Raza Jaffery

# How to use this

Each answer is short on purpose: say it in your own words, then point to the code, the graph or the number. The **★** questions are the ones examiners ask most often. Every member should be able to answer every section, not only their own part.

# 1. The project in general

**★ Q1. What does your project do, in one minute?**
A person picks six values about themselves (gender, age group, consumption level, shopping depth, student or not, city level). AdMatch scores all 300 ads in a fixed catalog for that person with a Factorization Machine we wrote in NumPy, and shows the 5 they are most likely to click, each with a reason. When you change a value, it shows the old and new lists side by side, marking which ads entered, left or moved. We trained it on real Taobao data and tested it on a later day it had never seen.

**★ Q2. What problem does it solve, and why does it matter?**
Most ads people see are irrelevant: in this data only about 6.7% of shown ads were clicked. If every user gets the same ads (for example, the most popular ones), engagement stays low. Real platforms predict the click-through rate (CTR) of each user–ad pair and show the highest first. We built a small, explainable version of that.

**Q3. What was your hypothesis, and was it confirmed?**
That six basic profile values carry enough information to rank a fixed set of ads in a personalised way. See section 9 for the numbers: the FM beat the same-list-for-everyone baseline on the test day, and different profiles got different lists. The effect is real but modest, because six values say little about what a person wants right now.

**Q4. What is out of scope?**
Creating or designing ads, real-time ad serving, deploying on a live platform, and collecting data from real people. The catalog is fixed; we only rank it.

**Q5. Who are the users?**
Shoppers, who see ads that suit them, and platform operators, who get more clicks from the same ad space. In our project it is a local demonstration page.

# 2. The data

**★ Q6. Which dataset did you use, and how big is it?**
The Taobao "Ad Display/Click Data" from Alimama, on Kaggle: 26,557,961 ad impressions from 1.14 million users over 8 days (6–13 May 2017). It comes as three files: `raw_sample.csv` (who saw which ad, and whether they clicked), `user_profile.csv` (user values) and `ad_feature.csv` (category, brand, price).

**★ Q7. Why only 300 ads? How did you choose them?**
The interface needs a fixed catalog that every user is scored against, and a laptop cannot comfortably handle 800,000 ads. We took the 300 ads shown most often, counting only the training days so the test day had no influence on the choice. That left 2,054,994 impressions, and 1,953,359 after joining with user profiles.

**Q8. Why were some rows dropped?**
101,635 impressions belonged to users with no row in `user_profile.csv`. Without their values the model has nothing to learn from for them.

**★ Q9. How did you handle missing values?**
Consumption level is missing for about half the rows and city level for about a quarter. We kept "unknown" as its own value instead of deleting those rows. Deleting them would throw away half the data. Also, "this user has no consumption level" may itself mean something (for example, a newer or less active account). Missing brands were also kept as "unknown".

**Q10. Why group price into ranges?**
The FM uses one-hot features, so a raw price would be a single number with a single weight, which forces a straight-line effect. Five equal-count ranges (¥2–89 up to ¥331–999) let each range have its own weight and its own embedding. It also gives readable reasons such as "people with your consumption level tend to click ads priced ¥331–999".

**★ Q11. What is one-hot encoding, and how do you store it?**
Each possible value becomes its own 0/1 column, for example "consumption = High". There are 488 columns in total. Each row has exactly one 1 per field (10 fields), so instead of storing 488 numbers per row we store the 10 column numbers that are 1. The model then only touches those 10 weights and 10 embeddings.

**Q12. Did you look at the data before modelling? What did you find?**
Yes (`src/eda.py`, figure `eda_click_rates.png`). The click rate varies only a little with each value. For example, age level 1 clicks 7.8% and age level 4 6.1%; students click 7.3% and non-students 6.6%; mid-priced ads (¥129–179) get 7.1% and expensive ones 6.3%. No single value is strong on its own. That is the motivation for a model that combines them and looks at user × ad pairs.

**Q13. Is the data balanced?**
No: only 6.7% of impressions are clicks. That is why we report AUC, log loss and Precision@K instead of accuracy.

**Q14. What about the `nonclk` and `pid` columns?**
`nonclk` is exactly `1 − clk`, so using it would leak the answer. We dropped it. `pid` is the ad slot position. A person using our interface has no position, so we left it out to keep training and use consistent.

# 3. The model

**★ Q15. What is a Factorization Machine? Explain the formula.**

ŷ = w₀ + Σᵢ wᵢxᵢ + Σᵢ<ⱼ ⟨vᵢ, vⱼ⟩ xᵢxⱼ

- w₀ is a global bias.
- Each feature i has a weight wᵢ (how much it raises or lowers clicks on its own).
- Each feature also has a small vector vᵢ of length k (its embedding).
- Every pair of active features adds the dot product of their vectors.

For example, if "consumption = High" and "price = ¥331–999" have vectors pointing the same way, the pair term is positive and the model raises the click chance. The sigmoid turns ŷ into a probability.

**★ Q16. Why an FM and not plain logistic regression?**
Logistic regression has only the bias and single weights, so "expensive ads" get the same push for every user. It cannot express "expensive ads work for high spenders but not for low spenders". That is an interaction, and the FM's pair terms model exactly that. We trained logistic regression as a baseline (it is our FM with k = 0) to measure what the pair terms add.

**Q17. Why not just give every pair of features its own weight (a degree-2 polynomial)?**
With 488 features there are about 119,000 pairs, and most pairs (a particular brand with a particular city level) appear rarely or never, so their weights could not be learned. The FM writes each pair weight as ⟨vᵢ, vⱼ⟩. A feature's vector is learned from all its pairs, so the model can still estimate a pair it has rarely seen. This is called factorising the interaction matrix.

**★ Q18. How do you compute the pair sum quickly?**
Directly, it is a double loop over pairs, O(n²k). We use the identity

Σᵢ<ⱼ ⟨vᵢ, vⱼ⟩ = ½ Σ_f [ (Σᵢ v_{i,f})² − Σᵢ v_{i,f}² ]

which is O(nk): square the sum, subtract the sum of squares, halve. With one-hot data only the 10 active features count. A test (`test_pair_identity`) confirms that both ways give the same number.

**Q19. What is an embedding here, and what is k?**
An embedding is the learned vector vᵢ for each feature. k is its length, chosen by tuning (see section 9). Larger k lets the model express more kinds of interaction, but it is slower and can overfit. It is the same idea as the embedding layer of a neural network.

**Q20. How is the FM related to neural networks or modern recommenders?**
DeepFM and similar models keep exactly this FM part and add a neural network next to it. The embedding table is the same thing as a neural embedding layer. Matrix factorisation for movie ratings is a special case of an FM with only two fields: user ID and item ID.

**Q21. Why didn't you use the user ID?**
The proposal requires that anyone can enter their own values and get recommendations. A user ID only helps users the model has already seen. Using only profile values makes the model work for a new person immediately (it avoids the cold-start problem), at the cost of less personal accuracy.

# 4. Training

**★ Q22. What loss do you minimise?**
Binary cross-entropy: L = −[y log p + (1−y) log(1−p)], with p = sigmoid(ŷ). We add L2 regularisation: ½λ times the squared weights and vectors of the features used in each row.

**★ Q23. Derive the gradients.**
Let g = p − y, the derivative of the loss with respect to ŷ (sigmoid + cross-entropy simplify to this).
- ∂L/∂w₀ = g.
- ∂L/∂wᵢ = g·xᵢ, which is g for each active feature, plus λwᵢ from L2.
- For the vectors: ∂ŷ/∂v_{i,f} = xᵢ(Σⱼ v_{j,f}xⱼ − v_{i,f}xᵢ), which is "the sum of all active vectors minus my own". So ∂L/∂vᵢ = g·(s − vᵢ) + λvᵢ, where s is the sum of the row's active vectors.

For a mini-batch we average g over the rows. Each row's contribution is added into the rows of the features it uses (we do that with `np.bincount`).

**★ Q24. How do you know your gradients are right?**
A numerical gradient check (`tests/test_gradients.py`). For every parameter we compute (L(θ+h) − L(θ−h)) / 2h with h = 10⁻⁶ and compare it with our formula. The largest relative difference is below 10⁻⁹ for k = 0, 3 and 8, so the formulas are correct.

**Q25. What is mini-batch gradient descent, and why mini-batches?**
Each update uses 1,024 rows. One row at a time is noisy and slow in Python. All 1.7 million rows at once gives one update per pass and needs a lot of memory. Mini-batches give many fairly stable updates per epoch and use fast NumPy array operations.

**Q26. What is Adagrad, and why did you try it?**
Each parameter gets its own step size: lr / √(sum of its past squared gradients). A common feature (gender = Female, in most rows) quickly gets small steps, while a rare brand keeps larger steps. That suits sparse one-hot data. We compared it with plain SGD in tuning (see section 9).

**★ Q27. How did you choose the settings?**
On a validation day, never the test day. We trained on days 1–6 and measured AUC on day 7:
- learning rate and L2 strength at k = 8,
- then k ∈ {0, 4, 8, 16, 32} at the best rate,
- then plain SGD for comparison.
Each run stopped early when validation AUC had not improved for 2 epochs. The best setting and its best epoch count were then retrained on days 1–7 and tested once on day 8.

**★ Q28. How did you check for overfitting?**
We plotted training and validation/test loss per epoch (`loss_validation.png`, `loss_final.png`). If training loss keeps falling while validation loss rises, the model is memorising. L2 regularisation, a small k and early stopping on the validation day control this.

**Q29. Why split by time instead of randomly?**
The model would be used to predict tomorrow from the past. A random split mixes days, so the model learns from day 8 and is tested on day 3. That uses the future to predict the past and makes results look better than they would be in real use.

**Q30. How long does training take?**
On a CPU laptop, a few seconds per epoch for about 1.7 million rows. The full settings search takes tens of minutes. No GPU is needed, because the model has only 488 × (k + 1) + 1 parameters.

# 5. Evaluation

**★ Q31. Why not accuracy?**
With 6.7% clicks, predicting "no click" every time gives 93.3% accuracy and is useless. We need metrics about ranking and probability quality.

**★ Q32. What is AUC? How do you compute it?**
The probability that a randomly chosen clicked impression gets a higher score than a randomly chosen non-clicked one. 0.5 is random and 1.0 is perfect. We compute it from ranks (the Mann–Whitney U statistic): sort by score, add up the ranks of the clicked rows, and subtract the minimum possible sum. Ties get the average rank. It does not depend on a threshold or on class balance.

**★ Q33. What does log loss tell you that AUC does not?**
AUC only checks the order. Log loss checks whether the probabilities themselves are right: if the model says 7%, do about 7% of those cases click? A model can rank well with badly scaled probabilities. We also show a calibration plot.

**★ Q34. What is Precision@K, and how did you define it?**
For each test-day user with at least K impressions and at least one click, we sort that user's impressions by score, take the top K, and measure the share that were clicked. Then we average over users and compare with the share a random order would give for the same users. Users see on average only about 2 catalog ads a day, so P@5 covers a small set of users. We report P@1 and P@3 too.

**Q35. What were your baselines?**
- A constant global click rate (AUC 0.5).
- Popularity: each ad's own click rate on the training days. Everyone gets the same list, which is the "status quo" from the proposal.
- Logistic regression (the FM with k = 0).
The FM is only worth having if it beats these.

**Q36. How did you show that recommendations are actually personalised?**
- We scored 600 random profiles and counted how many different top-5 lists appear.
- We measured the average overlap between two profiles' lists.
- For each field, we changed only that value and counted how many of the 5 ads changed (`value_effect.png`). That shows which values the model relies on most.

# 6. Recommendations and reasons

**★ Q37. How do you produce the top 5 for a new person?**
We build 300 rows: the person's 6 values plus each ad's 4 features. We score all 300 with the FM, sort by probability and take the first 5. This takes milliseconds.

**★ Q38. How are the reasons generated? Are they real?**
They come from the model's own score, not a separate explainer. The FM score is a sum of parts: bias, single weights and pair terms. Parts that involve only the user's values are the same for every ad, so they cannot change the order. We look at the user × ad pair terms (for example, consumption = High × price = ¥331–999). The two largest positive ones become the reason. If the ad's own appeal is in the top 20% of the catalog, we add "popular with all kinds of users". The interface also shows the full table of terms for the #1 ad.

**Q39. What does "matches" mean exactly? Is that causal?**
No, it is not causal. It means that in the training data, people with that value clicked ads with that feature more often than the rest of the model predicts. It is a learned association.

**Q40. How does the before/after comparison work?**
The page remembers the previous profile. After a change it computes both top-5 lists. For each new ad it marks "new in list", "moved up n", "moved down n" or "same place", and it marks the old ads that left.

# 7. Implementation

**Q41. What did you write yourselves, and what libraries did you use?**
Ours, in NumPy:
- the FM (forward pass, loss, gradients)
- SGD and Adagrad
- AUC, log loss, ROC, Precision@K
- the training loop, ranking, comparison and reasons
Libraries: Pandas only reads and joins the CSV files, Matplotlib draws graphs and Streamlit shows the page. No scikit-learn, PyTorch or TensorFlow.

**Q42. How do you read a 1.1 GB file on an 8 GB laptop?**
In chunks of 2 million rows, twice. The first pass counts impressions per ad per day to choose the catalog. The second keeps only the rows of those 300 ads.

**Q43. How did you test the code before the real data arrived?**
We generated a small fake dataset in exactly the Taobao format, with two hidden patterns (consumption × price, gender × category). The FM found both, and the reasons named them. That shows the training and reasons work. The numbers from fake data are not reported as results.

# 8. Limitations, ethics, and what next

**★ Q44. What are the main limitations?**
- Six coarse values carry weak signal, so AUC is modest.
- Only 300 ads and 8 days of data.
- Ads are anonymous IDs, so the interface can't show products.
- A click is only a rough sign of interest.
- One test day is a single snapshot.
- Age and city levels have no published meaning, so they are shown as levels.

**★ Q45. Is it fair to use gender?**
Gender is in the dataset and the proposal lists it as an input, and it does change the recommendations. It can also reinforce stereotypes (showing some categories only to one gender). In a real system this should be reviewed, and the model can be retrained without gender to see how much accuracy it costs. Users can choose any value, and nothing they enter is stored.

**Q46. Privacy?**
We only use the anonymised public dataset, with no names. The interface does not save what users enter.

**Q47. How would you improve it?**
- Add user history (recently viewed categories).
- Use more ads and more days.
- Try a field-aware FM or DeepFM.
- Use the ad position as a training-only feature.
- Run A/B tests online.
- Re-weight to reduce popularity bias.

**Q48. What happens to a value the model never saw, such as a new city level?**
It has no column in the vocabulary, so the interface only offers values that exist in the data. A real system would map unseen values to "unknown".

**Q49. Course link: where do the course concepts appear?**

| Course concept | Where it appears in AdMatch |
|---|---|
| Supervised binary classification | Click or no click |
| Optimisation | Gradient descent, mini-batches, learning rate, gradient check |
| Loss and regularisation | Cross-entropy, sigmoid, L2, early stopping, overfitting curves |
| Feature engineering | One-hot encoding, missing values as a category, price ranges |
| Evaluation | ROC/AUC, log loss, Precision@K, class imbalance, time-based split |
| Agents | PEAS (see `docs/problem_formulation.md`) |

**Q50. Who did what?**
Answer honestly, matching the team profile. Huzaifa: programming and the model. Ammar: data preparation and testing. Syed: documentation and presentation. Everyone took part in all of it. Each of you should be able to explain the FM formula and AUC.

# 9. Your results (know these numbers)

**★ Q51. What are your final results?**
On the unseen test day (13 May, 230,457 impressions), the FM scored AUC **0.5820**, log loss **0.2335** and Precision@5 **0.186**. Popularity scored AUC 0.5800 and P@5 0.185; logistic regression scored AUC 0.5805; a random order scores P@5 0.173.

**★ Q52. Your AUC is only 0.58. Isn't that bad?**
It is modest, and we expected that. Our data analysis showed every profile value moves the click rate by only about one percentage point. The input is six coarse values, with no browsing history and no user ID. Real CTR systems get much of their accuracy from a person's recent behaviour, which we left out so that anyone can use the system. What matters is that we beat every baseline on a later, unseen day, and that we measured whether the gain is real.

**★ Q53. The FM beats popularity by only 0.002. Is that just noise?**
We checked with a bootstrap over test users (200 resamples). The 95% interval for FM − popularity is +0.0004 to +0.0037. It doesn't include zero, so the gain is real, but small. Against logistic regression the gap is +0.0015, with an interval of −0.0001 to +0.0029, which is borderline. On the validation day, every FM with k ≥ 4 beat logistic regression.

**★ Q54. Was your hypothesis confirmed?**
Partly. The values do personalise the ranking:
- 105 distinct top-5 lists among 600 profiles
- changing one value swaps about 1 of the 5 ads
- the personalised ranking is statistically better than one list for everyone

But the improvement is small. Most predictable signal comes from the ads' own popularity.

**Q55. Which settings did you choose, and why?**
k = 16, Adagrad, learning rate 0.05, L2 = 10⁻³, 4 epochs. It had the best validation AUC (0.5882) on day 7. Most settings scored between 0.586 and 0.588, so the model is not sensitive to them. Adagrad beat plain SGD on log loss (0.2344 against 0.2363–0.2374).

**★ Q56. Your validation loss is lower than your training loss. How?**
The day-7 click rate (6.38%) is lower than the training average (about 6.8%), and cross-entropy is lower when the positive class is rarer. It is a difference in base rate, not a bug and not underfitting. AUC, which doesn't depend on the base rate, behaves normally.

**Q57. Is the model calibrated?**
The ordering is right: the predicted and actual click rates rise together across the 10 groups. But on average it predicts 7.0% against 6.3% actual, because clicks fell during the week and the model learned the week's average. Retraining on the most recent days, or re-centring the bias, would fix it.

**Q58. Which value changes the recommendations most?**
Age group (1.62 of 5 ads replaced on average), then shopping depth (0.94), consumption (0.92), gender (0.89) and city (0.86). Student status changes them least (0.59).

**Q59. How big is the model?**
488 features × (1 weight + 16 embedding numbers) + 1 bias = **8,297 parameters**. One epoch over 1.72 million rows takes about 6 seconds on a laptop CPU.

**Q60. If you had another month, what would raise the AUC most?**
Adding behaviour features from the dataset's behaviour log, such as the categories a user browsed recently, because that is where most of the personal signal is. Then a field-aware FM, more ads, and retraining on rolling days.

**Q61. What is Precision@5 measured on, exactly?**
The 2,170 test users who saw at least 5 catalog ads that day and clicked at least one. P@1 uses 13,196 users and P@3 uses 4,781. Most users saw only about 2 catalog ads a day, so P@5 covers a small group. That is why we also report P@1 and P@3.

**Q62. Did you ever look at the test day while tuning?**
No. Settings and the number of epochs were chosen on day 7, and the catalog was chosen from training-day counts. Day 8 was used once, for the final numbers. The final loss graph shows day 8 only for reporting; nothing was selected from it.
