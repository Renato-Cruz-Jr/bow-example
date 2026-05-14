from sklearn.feature_extraction.text import CountVectorizer

def executar_exemplo_didatico():
    print("--- INICIANDO EXEMPLO DIDÁTICO (BAG-OF-WORDS) ---\n")

    # 1. Criação do nosso Corpus pequeno (como exigido nas regras)
    corpus = [
        "O aprendizado de máquina é fascinante.",
        "Máquina que aprende é a máquina do futuro.",
        "O aluno estuda aprendizado profundo."
    ]

    print("Corpus Original:")
    for i, frase in enumerate(corpus):
        print(f"Texto {i+1}: {frase}")
    print("-" * 40)

    # 2. Inicialização do Vectorizer (Modelo BoW)
    # lowercase=True (padrão) já converte tudo para minúsculas
    vectorizer = CountVectorizer()

    # Treina (aprende o vocabulário) e transforma (gera a matriz numérica)
    X = vectorizer.fit_transform(corpus)

    # 3. Exibir o Dicionário Gerado
    print("\nVocabulário Gerado (Dicionário do Modelo):")
    # sorted apenas para mostrar as palavras em ordem alfabética para facilitar
    vocabulario = sorted(vectorizer.vocabulary_.items(), key=lambda x: x[1])
    for palavra, indice in vocabulario:
        print(f"Índice {indice} -> {palavra}")

    # 4. Exibir a Matriz Final Legível
    print("\nMatriz Final (Representação Matemática):")
    print(X.toarray())
    print("\nLógica da Matriz: Cada linha é um texto, cada coluna é um índice do vocabulário contando a frequência das palavras.")

    # 5. Prova do conceito: Frase inédita com palavras fora do vocabulário
    frase_nova = ["O gato estuda a máquina voadora!"]
    X_novo = vectorizer.transform(frase_nova)

    print("\n" + "="*50)
    print("TESTE DE ROBUSTEZ: Inserindo frase nova com palavras desconhecidas")
    print("Frase nova: 'O gato estuda a máquina voadora!'")
    print("\nNova matriz gerada (Ignorando 'gato' e 'voadora'):")
    print(X_novo.toarray())
    print("="*50 + "\n")

if __name__ == "__main__":
    executar_exemplo_didatico()
