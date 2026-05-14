import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np
import sys
import os

def executar_exemplo_real():
    print("--- INICIANDO EXEMPLO REAL MASSIVO (BAG-OF-WORDS) ---\n")
    
    # Arquivo escolhido: Olist Dataset
    csv_file = 'olist_order_reviews_dataset.csv'
    
    # Verifica se o arquivo existe, senão, vamos avisar e tentar criar uma amostra generativa para não dar erro
    if not os.path.exists(csv_file):
        print(f"AVISO: O arquivo '{csv_file}' não foi encontrado na pasta.")
        print("Para a apresentação real, certifique-se de baixar um dataset real do Kaggle.")
        print("Criando uma estrutura de demonstração provisória para provar a lógica...\n")
        # Gerando dados massivos sintéticos focando num tamanho grande apenas para demonstrar esparsidade caso falte arquivo
        dados = {'texto': ['este produto é ótimo e muito bom ' * 5] * 5000 + 
                          ['horrível não recomendo quebrado ruim ' * 3] * 5000}
        df = pd.DataFrame(dados)
    else:
        # Ponto de entrada ideal se houver o CSV
        print(f"Carregando dataset '{csv_file}' ...")
        df = pd.read_csv(csv_file)
        
        # A coluna de texto no dataset da Olist
        coluna_dataset = 'review_comment_message' 
        
        # Filtrar apenas as linhas que realmente contêm texto escrito (remove valores NaN)
        df_tamanho_original = len(df)
        df = df.dropna(subset=[coluna_dataset]).copy()
        print(f"Valores vazios removidos: de {df_tamanho_original} para {len(df)} linhas válidas.")
        
        # Renomear para a padronização do restante do script e garantir formato string
        df.rename(columns={coluna_dataset: 'texto'}, inplace=True)
        df['texto'] = df['texto'].astype(str)

    print(f"Total de documentos (linhas) prontos para análise: {len(df)}\n")
    
    # 1. Utilizar CountVectorizer do scikit-learn otimizado
    # Usaremos max_features para limitar a explosão da RAM e simular o cenário de Big Data
    print("\nInicializando o modelo CountVectorizer...")
    start_mem = sys.getsizeof(df) / (1024 * 1024)
    
    vectorizer = CountVectorizer(
        max_features=10000, # Limita às 10 mil palavras mais frequentes
        stop_words=None, 
    )

    print("Processando corpus e construindo a matriz... Isso pode demorar um pouco.")
    X_real = vectorizer.fit_transform(df['texto'])
    
    # 2. Comprovando estatísticas reais da Maldição da Dimensionalidade
    print("\n" + "="*50)
    print("RESUMO DO MODELO EM BIG DATA:")
    print("="*50)
    
    print(f"1. Quantidade de documentos processados: {X_real.shape[0]}")
    print(f"2. Tamanho do Vocabulário (Colunas Geradas): {X_real.shape[1]}")
    
    # 3. Exibir esparsidade e economia da matriz
    total_celulas = X_real.shape[0] * X_real.shape[1]
    celulas_preenchidas = X_real.nnz
    celulas_vazias = total_celulas - celulas_preenchidas
    esparsidade_percentual = (celulas_vazias / total_celulas) * 100

    print(f"3. Células totais na matriz: {total_celulas:,}")
    print(f"4. Células reais (não-zero): {celulas_preenchidas:,}")
    print(f"5. ESPARSIDADE DA MATRIZ: {esparsidade_percentual:.4f}% da matriz é apenas código morto (ZEROS)!")
    
    # O uso da memória RAM (Mbytes) da matriz esparsa atual
    memoria_esparsa = X_real.data.nbytes / (1024 * 1024)
    # Computar o que seria na memoria densa
    memoria_densa = (total_celulas * 8) / (1024 * 1024 * 1024) # Gigabytes (8 bytes per float64)

    print("\nIMPACTO DE MEMÓRIA:")
    print(f"-> Memória consumida pela Matriz Esparsa (scikit-learn): {memoria_esparsa:.2f} MB")
    print(f"-> Memória SE TENTÁSSEMOS carregar como Matriz Densa normal: {memoria_densa:.2f} GB (!)")
    print("\nConclusão visual da Teoria 1.4: Sem o tratamento focado na esparsidade, o computador travaria.")
    print("="*50)

if __name__ == "__main__":
    executar_exemplo_real()
