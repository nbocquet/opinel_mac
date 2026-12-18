| Modèle | Approche | Juste | Partiel | Faux | Score* | Simple | Combinée | Obsolète | Pièges refusés | Refus à tort | Refus parasite | Bonne page citée | Latence moy. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| opinel | long | 41 | 7 | 7 | 81 % | 19/22 | 4/10 | 8/13 | 10/10 | 3 | 13 | 39/45 | 10.6 s |
| opinel | lora | 15 | 4 | 36 | 31 % | 3/22 | 1/10 | 2/13 | 9/10 | 13 | 0 | 10/45 | 2.2 s |
| opinel | rag | 45 | 5 | 5 | 86 % | 21/22 | 7/10 | 8/13 | 9/10 | 4 | 14 | 38/45 | 8.7 s |
| opinel | rag_lora | 38 | 7 | 10 | 75 % | 19/22 | 3/10 | 7/13 | 9/10 | 5 | 0 | 16/45 | 5.3 s |
| qwen | long | 49 | 3 | 3 | 92 % | 22/22 | 8/10 | 13/13 | 6/10 | 0 | 0 | 42/45 | 3.7 s |
| qwen | lora | 23 | 5 | 27 | 46 % | 9/22 | 3/10 | 3/13 | 8/10 | 6 | 0 | 18/45 | 2.3 s |
| qwen | rag | 49 | 3 | 3 | 92 % | 21/22 | 8/10 | 12/13 | 8/10 | 0 | 0 | 44/45 | 6.4 s |
| qwen | rag_lora | 46 | 5 | 4 | 88 % | 21/22 | 6/10 | 12/13 | 7/10 | 0 | 0 | 26/45 | 6.4 s |

Refus parasite : réponse juste ou partielle suivie d'un refus (« Je ne trouve pas… ») qui la contredit.

* Score = (justes + 0,5 × partiels) / questions. Colonnes par catégorie : réponses justes.
