import pickle
import pandas as pd

def debug():
    with open("modelo_factcheck.pkl", "rb") as f:
        modelo = pickle.load(f)
    
    vect = modelo.named_steps['tfidfvectorizer']
    clf = modelo.named_steps['logisticregression']
    
    feature_names = vect.get_feature_names_out()
    coefs = clf.coef_[0]
    
    term_impact = pd.DataFrame({'term': feature_names, 'coef': coefs})
    
    print("Termos que MAIS puxam para VERDADEIRO (1):")
    print(term_impact.sort_values(by='coef', ascending=False).head(20))
    
    print("\nTermos que MAIS puxam para FALSO (0):")
    print(term_impact.sort_values(by='coef', ascending=True).head(20))

if __name__ == "__main__":
    debug()
