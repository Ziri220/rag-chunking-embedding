# Exercice 2 : analyse

Corpus : 15 documents sur la cybersécurité. Chiffres complets : `results/ex2_stats.csv`.

| Config | Nb. chunks | Moyenne (car.) | Min | Max |
|---|---|---|---|---|
| C3 (500 car., overlap 100) | 749 | 496 | 102 | 500 |
| W3 (100 mots, overlap 20) | 575 | 644 | 175 | 971 |
| S3 (5 phrases, overlap 1) | 662 | 559 | 40 | 1381 |
| P1 (paragraphes, max 1000 car.) | 379 | 784 | 49 | 999 |

## Avantages et limites (question 4.5.6)
- **Caractères** : taille très régulière et code simple, mais coupe les mots et les phrases.
- **Mots** : ne coupe pas les mots ; peut couper une phrase ou une liste.
- **Phrases** : phrases entières ; taille très variable (40 à 1381 caractères pour S3).
- **Paragraphes** : respecte la structure ; dépend d'une bonne extraction et demande une règle pour les blocs longs.

## Questions 4.6
1. **Trop petits ou trop grands ?** Trop petits : le contexte manque et un passage seul ne répond pas à la question. Trop grands : plusieurs sujets sont mélangés, le vecteur est moins précis, et le texte peut être tronqué par la limite du modèle.
2. **Intérêt du chevauchement ?** Il évite de perdre une information située à la frontière entre deux chunks.
3. **Améliore-t-il toujours les résultats ?** Non. Il ajoute des chunks (C2 : 604, C3 : 749), donc du temps et de la place, et le Top-K peut contenir des passages presque identiques. Son effet se vérifie avec les métriques.
4. **Mots plus cohérent que caractères ?** En partie : les mots restent entiers, mais les phrases peuvent toujours être coupées.
5. **Les phrases gardent-elles toujours une information cohérente ?** Non. Une phrase avec « il » ou « cette méthode » peut dépendre d'une phrase située dans un autre chunk, et un groupe de phrases peut couvrir deux sections.
6. **Difficultés des paragraphes ?** Longueurs très inégales, listes séparées de leur phrase d'introduction, titres isolés, tableaux mal extraits. Règle choisie : au-delà de 1000 caractères, on coupe entre phrases, puis entre mots ; un titre reste avec le texte qui le suit.

# Exercice 4 : questions 6.3
1. **Rôle de FAISS ?** Stocker les vecteurs et trouver rapidement les plus proches de la requête.
2. **Pourquoi ne produit-il pas les embeddings ?** C'est une bibliothèque de recherche numérique : elle ne traite pas le texte. Les vecteurs viennent du modèle d'embedding.
3. **Le score est-il une probabilité ?** Non. Ici c'est un cosinus, entre -1 et 1 ; les scores ne somment pas à 1 et leur échelle dépend du modèle.
4. **Pourquoi conserver les chunks et les métadonnées ?** L'index ne contient que des vecteurs et renvoie des positions. Il faut la liste des chunks pour retrouver le texte, la source et la page.
