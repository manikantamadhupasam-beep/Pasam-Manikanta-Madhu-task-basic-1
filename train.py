"""Train and evaluate sentiment classifiers on an untouched test split."""
import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
from preprocessing import TextTokenizer, check_wordnet
ROOT=Path(__file__).resolve().parent
LABELS=['negative','neutral','positive']

def clean_data(df):
    df=df.rename(columns={'airline_sentiment':'sentiment'}) if 'sentiment' not in df else df
    if not {'text','sentiment'} <= set(df.columns): raise ValueError('CSV requires text and sentiment (or airline_sentiment) columns.')
    raw=len(df); df=df[['text','sentiment']].dropna().copy()
    df['text']=df.text.astype(str).str.strip()
    df['sentiment']=df.sentiment.astype(str).str.strip().str.lower()
    df=df[df.sentiment.isin(LABELS) & df.text.str.contains(r'[A-Za-z]',regex=True)] .copy()
    valid=len(df)
    df['key']=df.text.str.lower().str.replace(r'https?://\S+|www\.\S+|@\w+',' ',regex=True).str.replace(r'\s+',' ',regex=True).str.strip()
    conflict=df.groupby('key').sentiment.transform('nunique')>1
    n_conflicts=int(conflict.sum()); df=df[~conflict]
    df=df.drop_duplicates('key').drop(columns='key').reset_index(drop=True)
    return df, {'raw':raw,'invalid_or_missing':raw-valid,'conflicting_rows':n_conflicts,'duplicate_rows':valid-n_conflicts-len(df),'cleaned':len(df)}

def make_pipeline(model, wordnet):
    return Pipeline([('tfidf',TfidfVectorizer(tokenizer=TextTokenizer(wordnet),token_pattern=None,lowercase=False,ngram_range=(1,2),sublinear_tf=True)),('model',model)])

def train(csv_path, out, demo=False, wordnet=True):
    if wordnet: check_wordnet()
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    df,log=clean_data(pd.read_csv(csv_path))
    if set(df.sentiment)!=set(LABELS) or df.sentiment.value_counts().min()<10: raise ValueError('Need at least 10 cleaned records per class.')
    X_train,X_test,y_train,y_test=train_test_split(df.text,df.sentiment,test_size=.2,random_state=42,stratify=df.sentiment)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    models={'Logistic Regression':LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42),'Linear SVM':LinearSVC(class_weight='balanced',random_state=42),'Dummy baseline':DummyClassifier(strategy='most_frequent')}
    pipes={k:make_pipeline(v,wordnet) for k,v in models.items()}
    comparison=[]
    for name,pipe in pipes.items():
        scores=cross_val_score(pipe,X_train,y_train,cv=cv,scoring='f1_macro',error_score='raise')
        comparison.append({'model':name,'cv_macro_f1':scores.mean(),'cv_std':scores.std()})
    comp=pd.DataFrame(comparison).sort_values('cv_macro_f1',ascending=False)
    best=comp[comp.model!='Dummy baseline'].iloc[0].model
    model=pipes[best].fit(X_train,y_train); pred=model.predict(X_test)
    report=classification_report(y_test,pred,labels=LABELS,output_dict=True,zero_division=0)
    metrics={'dataset':'synthetic demo' if demo else str(csv_path),'wordnet_lemmatization':wordnet,'selected_model':best,'train_records':len(X_train),'test_records':len(X_test),'accuracy':accuracy_score(y_test,pred),'macro_f1':f1_score(y_test,pred,average='macro'),'weighted_f1':f1_score(y_test,pred,average='weighted'),'cv_macro_f1':float(comp.loc[comp.model==best,'cv_macro_f1'].iloc[0]),**log}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); comp.to_csv(out/'model_comparison.csv',index=False)
    pd.DataFrame(report).T.to_csv(out/'classification_report.csv'); (out/'cleaning_log.json').write_text(json.dumps(log,indent=2))
    joblib.dump({'pipeline':model,'metadata':metrics},out/'sentiment_model.joblib')
    prefix='Synthetic demo | ' if demo else ''
    def save(name):
        plt.tight_layout(); plt.savefig(out/name,dpi=140,bbox_inches='tight'); plt.close()
    df.sentiment.value_counts().reindex(LABELS).plot.bar(rot=0); plt.title(prefix+'Class distribution'); plt.ylabel('Records'); save('01_class_distribution.png')
    for label in LABELS: plt.hist(df.loc[df.sentiment==label,'text'].str.split().str.len(),bins=12,alpha=.45,label=label)
    plt.legend(); plt.title(prefix+'Text length distribution'); plt.xlabel('Words'); save('02_text_length.png')
    plt.barh(comp.model,comp.cv_macro_f1,xerr=comp.cv_std); plt.xlim(0,1.12); plt.xlabel('Macro F1 (5-fold CV)'); plt.title(prefix+'Model comparison'); save('03_model_comparison.png')
    ConfusionMatrixDisplay.from_predictions(y_test,pred,labels=LABELS,cmap='Blues'); plt.title(prefix+'Confusion matrix'); save('04_confusion_matrix.png')
    pd.DataFrame(report).T.loc[LABELS,['precision','recall','f1-score']].plot.bar(rot=0); plt.ylim(0,1.1); plt.title(prefix+'Class metrics'); save('05_class_metrics.png')
    names=model.named_steps['tfidf'].get_feature_names_out(); coef=model.named_steps['model'].coef_; classes=model.named_steps['model'].classes_
    fig,axes=plt.subplots(1,3,figsize=(11,4))
    for ax, label, weights in zip(axes,classes,coef):
        idx=np.argsort(weights)[-8:]; ax.barh(names[idx],weights[idx]); ax.set_title(label)
    fig.suptitle(prefix+'Top positive model weights per class'); save('06_feature_weights.png')
    weakest=min(LABELS,key=lambda c:report[c]['f1-score'])
    (out/'insights.txt').write_text(f"Dataset: {metrics['dataset']}\nSelected by training-only CV: {best}\nTest accuracy: {metrics['accuracy']:.3f}; macro F1: {metrics['macro_f1']:.3f}\nLowest F1 class: {weakest}.\nResults are limited to this dataset; sarcasm, domain shifts and mixed sentiment can cause errors.\n"+('Synthetic examples only; not real-world evidence. WordNet unavailable during demo if disabled.\n' if demo else 'Airline tweets do not establish restaurant or product review accuracy.\n'))
    print(json.dumps(metrics,indent=2)); return metrics

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--demo',action='store_true'); p.add_argument('--csv',type=Path); p.add_argument('--no-wordnet',action='store_true'); a=p.parse_args()
    csv=a.csv or ROOT/'data'/('demo_sentiment.csv' if a.demo else 'Tweets.csv')
    if not csv.exists(): p.error(f'Missing {csv}. Download Tweets.csv or run --demo.')
    train(csv,ROOT/'outputs'/('demo' if a.demo else 'real'),a.demo,not a.no_wordnet)
