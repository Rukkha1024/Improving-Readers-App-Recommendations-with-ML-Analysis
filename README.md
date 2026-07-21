# Readers Book Discovery Analysis

[한국어](README.ko.md)

This project was completed for the `Data Prediction Model` course in spring 2023. It analyzes saved highlights and reading behavior from **Readers**, a reading platform, and proposes approaches to book discovery and Book Club candidate selection.

## Project at a Glance

| Analysis | Data | Method | Output | Use |
| --- | --- | --- | --- | --- |
| Highlight analysis | User age, saved highlights, books, pages | Korean noun extraction and term frequency–inverse document frequency (TF-IDF) by age group | Distinctive keywords and related highlights by age group | Content discovery for user groups |
| Book Club candidate analysis | Book categories, ratings, reading status, highlight counts, publishers | Latent Dirichlet allocation (LDA) topic modeling, interest mapping, and logistic regression | Candidate book rankings by interest area | Book Club candidate selection |

## Problem Definition

1. Can memorable passages saved by readers serve as signals for discovering other books and content?
2. Can behavioral indicators such as ratings, reading status, completion rate, and highlight counts support candidate book selection alongside genre?
3. Can mapping user interests to book categories help users discover books for Book Clubs?

## Service Context

Readers is a reading platform where users record the books they have read, save memorable passages, and share reviews. This project explored ways to improve its `Book Club` feature, where multiple users read the same book.

<img src="https://github.com/Rukkha1024/Improving-Readers-App-Recommendations-with-ML-Analysis/assets/128712657/c7b71d73-baf5-4b3d-9474-6b770356b249" width="96" alt="Readers app icon">

## Data

The analysis used the following data.

| Dataset | Key information |
| --- | --- |
| User | User ID, birth year |
| User Book | User ID, book ID, rating, reading status |
| Book | Book ID, title, ISBN, page count, publisher |
| Book Category | Links between books and categories |
| User Category | Interest areas selected by users |
| Scrap | User ID, book ID, saved passage, page |
| Book Club | Books included in Book Clubs |
| Kyobo source | Kyobo Book Centre book identifiers |

## Analysis Workflow

```mermaid
flowchart LR
    A["User, book, and highlight data"] --> B["Join and clean"]
    B --> C["Highlight analysis"]
    B --> D["Book Club candidate analysis"]

    C --> C1["Extract Korean nouns"]
    C1 --> C2["Calculate TF-IDF by age group"]
    C2 --> C3["Identify distinctive keywords and related highlights"]

    D --> D1["Clean book categories"]
    D1 --> D2["Classify topics with LDA"]
    D2 --> D3["Map topics to user interests"]
    D3 --> D4["Rank candidates using behavioral indicators"]
```

## 1. Content Discovery from Saved Highlights

### Approach

1. Joined each highlight with the user's age and the book title.
2. Removed non-Korean characters and selected stop expressions.
3. Extracted nouns with `KoNLP`.
4. Grouped users into their 20s, 30s, 40s, and age 50 or older.
5. Applied TF-IDF to word frequencies within each age group to find distinctive terms.
6. Retrieved books and highlights containing each group's leading terms.

### Results

- Self-development books and passages appeared among the top results for users in their 20s.
- A specific poet and related literary works were concentrated among the top results for users in their 30s.
- Religious books appeared among the top results for users in their 40s.
- Expressions about age and reflection appeared for users in their 50s or older.

## 2. Book Club Candidate Analysis

### Approach

1. Created book-level features such as page count, publisher catalog size, rating, number of raters, reading-status ratios, and highlight count.
2. Extracted nouns from hierarchical category text and modeled topics with LDA.
3. Mapped the resulting topics to user interests in the app.
4. Trained a logistic regression model with existing Book Club and Kyobo source books as the positive class.
5. Filtered books by interest and ranked candidates by model score.

### Personal Finance Recommendation Results

| Rank | Book |
| ---: | --- |
| 1 | 돈, 뜨겁게 사랑하고 차갑게 다루어라 |
| 2 | 왜 주식인가 — 부자가 되려면 자본이 일하게 하라 |
| 3 | 워런 버핏과의 점심식사 — 가치투자자로 거듭나다 |
| 4 | 현명한 투자자 |
| 5 | 네이버 증권으로 배우는 주식투자 실전 가이드북 |
| 6 | 전설로 떠나는 월가의 영웅 |
| 7 | 투자에 대한 생각 |
| 8 | 위대한 기업에 투자하라 |
| 9 | 나의 첫 주식 교과서 |
| 10 | 기업공시 완전정복 |

Completion rate and average rating emerged as key features in the model's candidate selection.

## Conclusion

- TF-IDF by age group identified distinctive keywords and related content for each user group.
- Reading-behavior indicators, including completion rate and average rating, were used to select Book Club candidate books.
- Mapping book categories to user interests produced candidate lists for each interest area.

## Limitations

- The highlight data needs a way to distinguish quoted book passages from notes written by users.
- Korean text cleaning remains limited.
- The logistic regression model had low specificity.
- Predictions were concentrated among books in certain interest areas.
- User interest areas need finer categorization.

## Repository Structure

```text
.
├── README.md
├── README.ko.md
├── scripts/
│   ├── 01_highlight_tfidf_analysis.R
│   └── 02_book_club_candidate_analysis.R
└── archive/
    └── original/
        ├── tf-idf 기반 도서 및 문구 추천 알고리즘.R
        └── 책 카테고리 별 북클럽 책 추천 서비스.R
```

### Code

- [`01_highlight_tfidf_analysis.R`](scripts/01_highlight_tfidf_analysis.R): cleans saved highlights, extracts nouns, calculates TF-IDF by age group, and retrieves related passages
- [`02_book_club_candidate_analysis.R`](scripts/02_book_club_candidate_analysis.R): creates book features, constructs LDA topics, maps interests, trains a logistic regression model, and ranks candidates
- [`archive/original`](archive/original): code submitted for the course

## Technology

- **Language:** R
- **Data wrangling:** `dplyr`, `tidyr`, `readr`, `readxl`, `stringr`
- **Korean text analysis:** `KoNLP`, `tidytext`, `tm`
- **Topic modeling:** `topicmodels`, `ldatuning`
- **Modeling and evaluation:** `glm`, `caret`, `pROC`
- **Visualization:** `ggplot2`
