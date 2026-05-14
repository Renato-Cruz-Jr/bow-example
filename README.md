# Apresentação: Bag-of-Words (BoW)

Este repositório contém todo o material teórico e prático para a apresentação sobre o modelo Bag-of-Words (BoW) na disciplina de Mineração de Dados.

## 📂 Estrutura do Repositório

- `exemplo_didatico.py`: Script para execução do exemplo inicial, criando um Corpus manual e realizando o "Teste de Robustez" com palavras inéditas.
- `exemplo_real.py`: Script de aplicação prática em Big Data, utilizando o dataset "Olist" para comprovar a eficiência das matrizes esparsas.
- `Apresentacao-14052026.txt`: Arquivo original com as diretrizes do trabalho.
- `archive/`: Pasta contendo o ecossistema completo relacional do dataset "Olist" extraído do Kaggle.
- `olist_order_reviews_dataset.csv`: Base de dados de reviews de produtos extraída do dataset para execução rápida na raiz do projeto.

## 📦 Sobre o Dataset (Olist)

O dataset utilizado para o exemplo prático de Big Data é o **[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)**.

Trata-se de uma rica base comercial que contempla cerca de 100.000 pedidos anonimizados de lojas de e-commerce através da plataforma Olist, realizados no Brasil entre 2016 e 2018. O repositório completo divide as tabelas (encontradas na pasta `archive`) em temas relacionais sobre logística (CEP, cidade), pagamento, produtos descritos, status do pedido, etc.

**Por que este dataset foi selecionado?**
Para a nossa comprovação técnica da limitação do modelo **Bag-of-Words** (especialmente a explosão de colunas em linguagens muito dinâmicas), a tabela `olist_order_reviews_dataset.csv` se mostrou formidável. Ela contém dezenas de milhares de avaliações redigidas verdadeiramente por humanos com suas próprias idiossincrasias (texto autêntico e sem filtros). Isso nos gera um amontoado vasto de termos, gírias e palavras soltas fundamental para demonstrar matematicamente a geração massiva de *Matrizes Esparsas* na etapa de tokenização e extração de vocabulário, comprovando todos os pontos do estudo.

## 🚀 Passo a Passo de Execução

Abra o terminal na pasta do projeto e execute os comandos abaixo para configurar o ambiente:

1. **Criar o ambiente virtual:**
   ```powershell
   python -m venv .venv
   ```
2. **Ativar o ambiente virtual:**
   ```powershell
   .\.venv\Scripts\activate
   ```
3. **Instalar as dependências:**
   ```powershell
   pip install pandas scikit-learn numpy
   ```
4. **Executar os Scripts:**
   - Exemplo Didático: `python exemplo_didatico.py`
   - Exemplo Real: `python exemplo_real.py`

---

## 📊 Comprovação de Resultados e Interpretações Teóricas

Estes são os resultados documentados e interpretados como prova real dos conceitos apresentados:

### 1. Teste de Robustez (Exemplo Didático)
Ao inserir a frase *"O gato estuda a máquina voadora!"* no modelo já treinado sobre o nosso corpus inicial de 3 frases:
- O modelo gera a matriz: `[[0 0 0 0 0 1 0 0 1 0 0]]`
- **Comprovação:** O modelo identificou as palavras "estuda" e "máquina" (marcadas com 1), mas ignorou totalmente palavras desconhecidas como "gato" e "voadora", preenchendo o restante com zeros. Isso prova a **Limitação do Vocabulário Fixo** (Teoria 1.2), confirmando que a IA só "vê" o que aprendeu na construção do próprio dicionário.

### 2. Maldição da Dimensionalidade e Matriz Esparsa (Exemplo Real)
O processamento do CSV da *Olist* com 40.977 avaliações reais e um vocabulário top 10.000 apresentou os seguintes fatos:
- Foram geradas **409.770.000 células** na tabela matemática da IA.
- **Comprovação de Esparsidade:** 99.9035% da matriz foi apenas preenchida por ZEROS.
- **Comprovação de Economia Computacional:** Como ensinado na etapa "Maldição da Matriz Esparsa" (Teoria 1.4), se os zeros fossem armazenados numa matriz densa comum, o código consumiria instantaneamente **3.05 GB de RAM**. Graças à estrutura de Matriz Esparsa (que só registra os valores reais não-zero, preenchendo apenas 395.449 células), o consumo caiu drasticamente para irrisórios **3.02 MB**. Isso prova na prática o motivo pelo qual algoritmos modernos conseguem processar linguagem natural sem travar o computador.
