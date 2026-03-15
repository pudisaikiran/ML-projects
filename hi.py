# """
# Spam Classifier - End-to-End Training Script
# Run this once to generate vectorizer.pkl and model.pkl
# Place spam.csv in the same directory before running.
# """

# # ── 1. Imports ──────────────────────────────────────────────────────────────
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# import string
# import pickle
# import nltk

# from nltk.corpus import stopwords
# from nltk.stem.porter import PorterStemmer
# from wordcloud import WordCloud
# from collections import Counter

# from sklearn.preprocessing import LabelEncoder
# from sklearn.model_selection import train_test_split
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.naive_bayes import MultinomialNB, BernoulliNB, GaussianNB
# from sklearn.linear_model import LogisticRegression
# from sklearn.svm import SVC
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.neighbors import KNeighborsClassifier
# from sklearn.ensemble import (
#     RandomForestClassifier, AdaBoostClassifier,
#     BaggingClassifier, ExtraTreesClassifier,
#     GradientBoostingClassifier, VotingClassifier, StackingClassifier
# )
# from sklearn.metrics import accuracy_score, confusion_matrix, precision_score

# try:
#     from xgboost import XGBClassifier
#     USE_XGB = True
# except ImportError:
#     print("XGBoost not installed, skipping XGB classifier.")
#     USE_XGB = False

# # ── 2. NLTK Downloads ────────────────────────────────────────────────────────
# nltk.download('punkt')
# nltk.download('stopwords')
# nltk.download('punkt_tab')  # newer NLTK versions need this

# # ── 3. Load & Clean Data ─────────────────────────────────────────────────────
# print("\n=== Loading Data ===")
# df = pd.read_csv('spam.csv', encoding='latin-1')
# print("Shape before cleaning:", df.shape)

# # Drop unnamed columns
# df.drop(columns=[c for c in df.columns if 'Unnamed' in c], inplace=True)

# # Rename columns
# df.rename(columns={'v1': 'target', 'v2': 'text'}, inplace=True)

# # Encode target: ham=0, spam=1
# encoder = LabelEncoder()
# df['target'] = encoder.fit_transform(df['target'])

# # Drop duplicates
# df.drop_duplicates(keep='first', inplace=True)
# print("Shape after cleaning:", df.shape)
# print("Class distribution:\n", df['target'].value_counts())

# # ── 4. EDA ───────────────────────────────────────────────────────────────────
# print("\n=== Running EDA ===")

# # Feature engineering
# df['num_characters'] = df['text'].apply(len)
# df['num_words']      = df['text'].apply(lambda x: len(nltk.word_tokenize(x)))
# df['num_sentences']  = df['text'].apply(lambda x: len(nltk.sent_tokenize(x)))

# print("\nOverall stats:")
# print(df[['num_characters', 'num_words', 'num_sentences']].describe())
# print("\nHam stats:")
# print(df[df['target'] == 0][['num_characters', 'num_words', 'num_sentences']].describe())
# print("\nSpam stats:")
# print(df[df['target'] == 1][['num_characters', 'num_words', 'num_sentences']].describe())

# # Pie chart
# plt.figure()
# plt.pie(df['target'].value_counts(), labels=['ham', 'spam'], autopct="%0.2f")
# plt.title("Ham vs Spam Distribution")
# plt.savefig('plot_distribution.png', bbox_inches='tight')
# plt.close()

# # Histograms
# fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# sns.histplot(df[df['target'] == 0]['num_characters'], ax=axes[0], label='ham')
# sns.histplot(df[df['target'] == 1]['num_characters'], ax=axes[0], color='red', label='spam')
# axes[0].set_title("Num Characters Distribution")
# axes[0].legend()
# sns.histplot(df[df['target'] == 0]['num_words'], ax=axes[1], label='ham')
# sns.histplot(df[df['target'] == 1]['num_words'], ax=axes[1], color='red', label='spam')
# axes[1].set_title("Num Words Distribution")
# axes[1].legend()
# plt.savefig('plot_histograms.png', bbox_inches='tight')
# plt.close()

# # Correlation heatmap
# plt.figure(figsize=(6, 4))
# sns.heatmap(df[['target', 'num_characters', 'num_words', 'num_sentences']].corr(), annot=True)
# plt.title("Correlation Heatmap")
# plt.savefig('plot_heatmap.png', bbox_inches='tight')
# plt.close()

# # ── 5. Text Preprocessing ────────────────────────────────────────────────────
# print("\n=== Preprocessing Text ===")

# ps = PorterStemmer()

# def transform_text(text):
#     text = text.lower()
#     text = nltk.word_tokenize(text)

#     # Keep only alphanumeric tokens
#     y = [i for i in text if i.isalnum()]

#     # Remove stopwords and punctuation
#     y = [i for i in y if i not in stopwords.words('english') and i not in string.punctuation]

#     # Stem
#     y = [ps.stem(i) for i in y]

#     return " ".join(y)

# df['transformed_text'] = df['text'].apply(transform_text)
# print("Sample transformed texts:")
# print(df[['text', 'transformed_text']].head(3))

# # Word clouds
# wc = WordCloud(width=500, height=500, min_font_size=10, background_color='white')

# spam_wc = wc.generate(df[df['target'] == 1]['transformed_text'].str.cat(sep=" "))
# plt.figure(figsize=(10, 5))
# plt.imshow(spam_wc)
# plt.axis('off')
# plt.title("Spam Word Cloud")
# plt.savefig('plot_wordcloud_spam.png', bbox_inches='tight')
# plt.close()

# ham_wc = wc.generate(df[df['target'] == 0]['transformed_text'].str.cat(sep=" "))
# plt.figure(figsize=(10, 5))
# plt.imshow(ham_wc)
# plt.axis('off')
# plt.title("Ham Word Cloud")
# plt.savefig('plot_wordcloud_ham.png', bbox_inches='tight')
# plt.close()

# # Top 30 words bar charts
# spam_corpus = [word for msg in df[df['target'] == 1]['transformed_text'] for word in msg.split()]
# ham_corpus  = [word for msg in df[df['target'] == 0]['transformed_text'] for word in msg.split()]
# print(f"\nSpam corpus size: {len(spam_corpus)}")
# print(f"Ham corpus size:  {len(ham_corpus)}")

# fig, axes = plt.subplots(2, 1, figsize=(14, 10))
# spam_top = pd.DataFrame(Counter(spam_corpus).most_common(30), columns=['word', 'count'])
# ham_top  = pd.DataFrame(Counter(ham_corpus).most_common(30),  columns=['word', 'count'])
# sns.barplot(x='word', y='count', data=spam_top, ax=axes[0])
# axes[0].set_title("Top 30 Spam Words")
# axes[0].tick_params(axis='x', rotation=90)
# sns.barplot(x='word', y='count', data=ham_top, ax=axes[1])
# axes[1].set_title("Top 30 Ham Words")
# axes[1].tick_params(axis='x', rotation=90)
# plt.tight_layout()
# plt.savefig('plot_top_words.png', bbox_inches='tight')
# plt.close()

# # ── 6. Vectorization ─────────────────────────────────────────────────────────
# print("\n=== Vectorizing ===")
# tfidf = TfidfVectorizer(max_features=3000)
# X = tfidf.fit_transform(df['transformed_text']).toarray()
# y = df['target'].values
# print("Feature matrix shape:", X.shape)

# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=2
# )

# # ── 7. Train & Evaluate All Classifiers ─────────────────────────────────────
# print("\n=== Training All Classifiers ===")

# clfs = {
#     'SVC':      SVC(kernel='sigmoid', gamma=1.0),
#     'KN':       KNeighborsClassifier(),
#     'NB':       MultinomialNB(),
#     'DT':       DecisionTreeClassifier(max_depth=5),
#     'LR':       LogisticRegression(solver='liblinear', penalty='l1'),
#     'RF':       RandomForestClassifier(n_estimators=50, random_state=2),
#     'AdaBoost': AdaBoostClassifier(n_estimators=50, random_state=2),
#     'BgC':      BaggingClassifier(n_estimators=50, random_state=2),
#     'ETC':      ExtraTreesClassifier(n_estimators=50, random_state=2),
#     'GBDT':     GradientBoostingClassifier(n_estimators=50, random_state=2),
# }
# if USE_XGB:
#     clfs['xgb'] = XGBClassifier(n_estimators=50, random_state=2,
#                                   use_label_encoder=False, eval_metric='logloss')

# accuracy_scores  = []
# precision_scores = []

# for name, clf in clfs.items():
#     clf.fit(X_train, y_train)
#     y_pred = clf.predict(X_test)
#     acc  = accuracy_score(y_test, y_pred)
#     prec = precision_score(y_test, y_pred, zero_division=0)
#     accuracy_scores.append(acc)
#     precision_scores.append(prec)
#     print(f"{name:10s}  Accuracy: {acc:.4f}  Precision: {prec:.4f}")

# performance_df = pd.DataFrame({
#     'Algorithm': list(clfs.keys()),
#     'Accuracy':  accuracy_scores,
#     'Precision': precision_scores
# }).sort_values('Precision', ascending=False)
# print("\nPerformance summary (sorted by Precision):")
# print(performance_df.to_string(index=False))

# # Plot comparison
# perf_melt = performance_df.melt(id_vars='Algorithm')
# plt.figure(figsize=(12, 5))
# sns.catplot(x='Algorithm', y='value', hue='variable', data=perf_melt, kind='bar', height=5)
# plt.ylim(0.5, 1.0)
# plt.xticks(rotation=90)
# plt.title("Classifier Comparison")
# plt.savefig('plot_classifier_comparison.png', bbox_inches='tight')
# plt.close()

# # ── 8. Voting Classifier ──────────────────────────────────────────────────────
# print("\n=== Voting Classifier ===")
# svc_prob = SVC(kernel='sigmoid', gamma=1.0, probability=True)
# mnb_clf  = MultinomialNB()
# etc_clf  = ExtraTreesClassifier(n_estimators=50, random_state=2)

# voting = VotingClassifier(
#     estimators=[('svm', svc_prob), ('nb', mnb_clf), ('et', etc_clf)],
#     voting='soft'
# )
# voting.fit(X_train, y_train)
# y_pred_v = voting.predict(X_test)
# print(f"Voting  Accuracy:  {accuracy_score(y_test, y_pred_v):.4f}")
# print(f"Voting  Precision: {precision_score(y_test, y_pred_v):.4f}")

# # ── 9. Stacking Classifier ────────────────────────────────────────────────────
# print("\n=== Stacking Classifier ===")
# stacking = StackingClassifier(
#     estimators=[('svm', svc_prob), ('nb', mnb_clf), ('et', etc_clf)],
#     final_estimator=RandomForestClassifier()
# )
# stacking.fit(X_train, y_train)
# y_pred_s = stacking.predict(X_test)
# print(f"Stacking Accuracy:  {accuracy_score(y_test, y_pred_s):.4f}")
# print(f"Stacking Precision: {precision_score(y_test, y_pred_s):.4f}")

# # ── 10. Save Best Model (MultinomialNB) + Vectorizer ─────────────────────────
# print("\n=== Saving model.pkl and vectorizer.pkl ===")
# mnb_final = MultinomialNB()
# mnb_final.fit(X_train, y_train)
# y_pred_final = mnb_final.predict(X_test)
# print(f"Final MNB  Accuracy:  {accuracy_score(y_test, y_pred_final):.4f}")
# print(f"Final MNB  Precision: {precision_score(y_test, y_pred_final):.4f}")
# print(f"Final MNB  Confusion Matrix:\n{confusion_matrix(y_test, y_pred_final)}")

# pickle.dump(tfidf,      open('vectorizer.pkl', 'wb'))
# pickle.dump(mnb_final,  open('model.pkl',      'wb'))
# print("\n✅ vectorizer.pkl and model.pkl saved successfully!")

# # ── 11. Quick sanity check ────────────────────────────────────────────────────
# print("\n=== Sanity Check (loading pkl files) ===")
# loaded_tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
# loaded_model = pickle.load(open('model.pkl',      'rb'))

# test_msgs = [
#     "Congratulations! You've won a FREE prize. Call now to claim!",
#     "Hey, are you coming for lunch today?"
# ]
# for msg in test_msgs:
#     transformed = transform_text(msg)
#     vec = loaded_tfidf.transform([transformed]).toarray()
#     pred = loaded_model.predict(vec)[0]
#     label = "SPAM 🚨" if pred == 1 else "HAM ✅"
#     print(f"  [{label}] {msg}")

# print("\n✅ All done! Plots saved as PNG files in the same directory.")

from sklearn.naive_bayes import MultinomialNB

mnb = MultinomialNB()

mnb.fit(X_train, y_train)

y_pred = mnb.predict(X_test)

print(accuracy_score(y_test,y_pred))
print(precision_score(y_test,y_pred))

import pickle

pickle.dump(tfidf, open("vectorizer.pkl","wb"))
pickle.dump(mnb, open("model.pkl","wb"))
