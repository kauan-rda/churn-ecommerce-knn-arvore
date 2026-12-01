# churn-ecommerce-knn-arvore
# Previsão de Churn em E-commerce: KNN × Árvore de Decisão

Projeto avaliativo — Machine Learning e Visão Computacional (Módulo 1) · Autor: Kauan Raitz dos Anjos · Vídeo: https://drive.google.com/file/d/1gsvd6IauN3TRH4nHlFWQg23WInwtJ90O/view?usp=sharing

## 1. Problema de negócio
Um aplicativo de vendas precisa prever quais clientes estão prestes a abandonar a plataforma (Churn = 1) para oferecer cupons preventivos de retenção. Existem dois erros possíveis: Falso Positivo (cupom para quem ia continuar comprando) e Falso Negativo (perder o cliente sem tentar retê-lo). O projeto compara KNN e Árvore de Decisão e escolhe o modelo cujos erros menos custam ao negócio.

## 2. Base de dados
- Origem: base de e-commerce fornecida (`data/ecommerce_churn.csv`), com 5.630 clientes e 20 colunas.
- Alvo: `Churn` (1 = abandonou, 0 = ficou); 16,8% de churn.
- Após a limpeza: 5.074 linhas (556 duplicadas removidas), 19 colunas originais + 1 coluna criada.

### Dicionário de dados
| Coluna | Tipo | Descrição |
|---|---|---|
| CustomerID | identificador | ID único do cliente (removido: não é preditor) |
| Churn | alvo (0/1) | 1 = cliente abandonou a plataforma; 0 = continuou |
| Tenure | numérica | Tempo do cliente na plataforma (provavelmente em meses) |
| PreferredLoginDevice | categórica | Dispositivo preferido para login |
| CityTier | ordinal (1 a 3) | Categoria da cidade do cliente |
| WarehouseToHome | numérica | Distância entre o armazém e a casa do cliente |
| PreferredPaymentMode | categórica | Forma de pagamento preferida |
| Gender | categórica | Gênero do cliente |
| HourSpendOnApp | numérica | Horas gastas no app ou site |
| NumberOfDeviceRegistered | numérica | Quantidade de dispositivos cadastrados |
| PreferedOrderCat | categórica | Categoria de produtos mais pedida no último mês |
| SatisfactionScore | ordinal (1 a 5) | Nota de satisfação com o serviço |
| MaritalStatus | categórica | Estado civil |
| NumberOfAddress | numérica | Quantidade de endereços cadastrados |
| Complain | binária | Reclamação no último mês (1 = sim) |
| OrderAmountHikeFromlastYear | numérica | Aumento percentual no valor dos pedidos em relação ao ano anterior |
| CouponUsed | numérica | Cupons usados no último mês |
| OrderCount | numérica | Pedidos feitos no último mês |
| DaySinceLastOrder | numérica | Dias desde o último pedido |
| CashbackAmount | numérica | Cashback médio recebido |
| **cashback_por_pedido (NOVA)** | numérica | CashbackAmount ÷ OrderCount: cashback médio por pedido |

## 3. Pipeline
1. EDA: tamanho, tipos, describe, 4 gráficos e análise.
2. Limpeza: duplicadas (ignorando o ID), categorias unificadas (ex.: Phone → Mobile Phone), nulos (média se |assimetria| < 0,5; senão mediana) e outliers (clipping nos percentis 1 e 99, sem remover linhas).
3. Feature engineering: `cashback_por_pedido = CashbackAmount / OrderCount`.
4. One-Hot Encoding, split 80/20 estratificado, SMOTE somente no treino e StandardScaler somente para o KNN (a árvore dispensa escala: previsões idênticas com e sem escalonamento).
5. Modelagem: KNN (K = 3, 5, 7, 9, 15, 25) e Árvore (max_depth = 3, 5, 7, 10, 15, None), comparando treino × teste.
6. Avaliação: classification report, matrizes de confusão e análise de custo.

## 4. Resumo executivo (para a diretoria)

### Principais insights da EDA
- **Desbalanceamento:** só 16,8% dos clientes abandonaram a plataforma (cerca de 5 que ficam para cada 1 que sai). A acurácia sozinha engana: um modelo que sempre prevê “ficou” acertaria 83%. Por isso o treino foi balanceado e os modelos foram avaliados por recall e F1 da classe Churn.
- **Quem sai:** `Tenure` (correlação de −0,35 com o churn) e `Complain` (+0,25) são as variáveis mais ligadas ao abandono: clientes novos e clientes que reclamaram saem mais. Quem reclamou abandonou 31,7% das vezes, contra 10,9% de quem não reclamou.
- **Qualidade dos dados:** 556 registros duplicados estavam escondidos pelo `CustomerID` (em 546 pares os IDs diferem por exatamente 1.470); sete colunas tinham de 4,5% a 5,5% de nulos; e algumas categorias estavam escritas de dois jeitos.
- **Outliers:** várias variáveis de contagem têm cauda longa. Optei por limitar os valores (percentis 1 e 99), pois o KNN é sensível a extremos e a árvore não.

### Diagnóstico de overfitting
- **KNN:** com K=3 o F1 de treino é 0,926 e o de teste 0,704 (gap de 0,222). O gap cai com K maior (0,057 em K=25), mas o F1 de teste cai junto (0,520), então K grande evita decorar, mas perde utilidade. Escolhido: **K=3** (melhor F1 e recall de teste).
- **Árvore:** de `max_depth=7` para 10 o gap salta de 0,071 para 0,203, e sem limite a árvore decora o treino (F1 = 1,000). A profundidade 5 sofre underfitting. `max_depth` 15 e `None` empatam no teste (F1 = 0,691); escolhido: **15**, pelo menor gap.

### Comparação final (base de teste: 1.015 clientes, 168 realmente saíram)
| Métrica | KNN (K=3) | Árvore (max_depth=15) |
|---|---|---|
| Recall de Churn | 0,94 | 0,79 |
| Precisão de Churn | 0,56 | 0,62 |
| F1 de Churn | 0,70 | 0,69 |
| Acurácia | 0,87 | 0,88 |
| Falsos Positivos (cupom desnecessário) | 123 | 82 |
| Falsos Negativos (cliente perdido) | 10 | 36 |
| Churners capturados | 158 de 168 | 132 de 168 |

### Veredito
**Recomendo colocar o KNN (K=3) em produção.** Pela acurácia (0,87 × 0,88) e pelo F1 (0,70 × 0,69) os modelos empatam; quem decide é a matriz de confusão. O KNN captura 158 dos 168 clientes que sairiam (recall de 94%) e deixa escapar apenas 10, contra 36 da árvore. Em troca, gera 41 cupons desnecessários a mais (123 contra 82).

Esse é um bom negócio porque o erro mais caro é o Falso Negativo: perder o cliente significa perder a receita futura e ainda gastar para conquistar outro, enquanto o Falso Positivo custa apenas um cupom.

**Premissa de custo (hipotética):** cupom de R$ 20, variando quantas vezes perder um cliente custa mais que um cupom.

| Perder um cliente custa… | Custo total KNN (R$) | Custo total Árvore (R$) | Mais barato |
|---|---|---|---|
| 1× o cupom | 2.660 | 2.360 | Árvore |
| 3× o cupom | 3.060 | 3.800 | KNN |
| 5× o cupom | 3.460 | 5.240 | KNN |
| 10× o cupom | 4.460 | 8.840 | KNN |

O KNN compensa quando perder um cliente custa mais de cerca de 1,6 cupom (41 cupons extras ÷ 26 clientes salvos). Em e-commerce, esse limite é facilmente superado.

**O que a árvore aprendeu:** `Tenure` é, de longe, a variável mais importante (cerca de 0,34), seguida de `CashbackAmount`, `WarehouseToHome` e `cashback_por_pedido`, a coluna criada neste projeto, que ficou em 4º lugar. Clientes novos devem ser o público prioritário da campanha.

**Ressalvas:** o KNN exige escalonamento, guarda toda a base de treino (previsão mais lenta) e não explica suas decisões; a árvore é explicável. Para reduzir o desperdício do KNN, dá para usar ações mais baratas que um cupom (e-mail, notificação) nos casos de menor certeza.

## 5. Como executar
Instale as dependências com `pip install -r requirements.txt`, abra `projeto_churn.ipynb` e rode todas as células (Restart & Run All).

## 6. Estrutura do repositório
`data/` (base) · `projeto_churn.ipynb` (código) · `requirements.txt` · `README.md`

## 7. Limitações
- Medianas e limites de outliers foram calculados antes do split, seguindo o roteiro da atividade.
- A base contém clientes quase idênticos, então as métricas podem ser otimistas para clientes novos.
- O SMOTE pode gerar valores fracionários nas colunas One-Hot.
- Os valores em reais da análise de custo são hipotéticos; a conclusão depende da razão entre o custo de perder um cliente e o de um cupom.
