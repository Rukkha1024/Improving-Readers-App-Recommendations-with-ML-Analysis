# ==============================================================================
# Readers Book Discovery Analysis
# Script 01: Highlight TF-IDF Analysis
# ==============================================================================
#
# Original project: 2023-1 Data Prediction Model course project
#
# Archive status:
#   The original datasets are no longer available. This script reorganizes the
#   analysis workflow preserved in the original coursework source so that the
#   intent of each step is easier to inspect.
#
# Reproducibility:
#   This script cannot currently be executed end-to-end. No missing data,
#   outputs, or performance results have been recreated or inferred.
#
# Expected files:
#   01_user.xlsx, 04_user_book.xlsx, 05_book.xlsx, 08_scrap.xlsx
#
# The untouched submission is available in archive/original/.
# ==============================================================================

# 1. Dependencies --------------------------------------------------------------

library(readxl)
library(dplyr)
library(stringr)
library(KoNLP)
library(tidyr)
library(tidytext)
library(ggplot2)


# 2. Load the original tables --------------------------------------------------

scrap <- read_excel("08_scrap.xlsx")
user <- read_excel("01_user.xlsx")
user_book <- read_excel("04_user_book.xlsx")
book <- read_excel("05_book.xlsx")


# 3. Join highlights to book and user metadata --------------------------------

scrap_with_title <- scrap %>%
  inner_join(
    book %>% distinct(id, title),
    by = c("book_id" = "id")
  ) %>%
  select(-book_id) %>%
  rename(book_title = title)

# NOTE: This object was created in the original analysis but was not joined
# into the later workflow. It is retained to document the apparent intent to
# consider books with ratings of four or higher.
filtered_books <- user_book %>%
  filter(rate >= 4)

age_content <- scrap_with_title %>%
  inner_join(user, by = "user_id") %>%
  select(age = birth_year, content, book_title, page) %>%
  mutate(
    # REPRODUCIBILITY NOTE: The original script used the execution year. This
    # means age-group membership changes when the script is rerun in a later
    # year. The expression is preserved because the exact reference date is
    # not available.
    age = as.numeric(format(Sys.Date(), "%Y")) - as.numeric(age) + 1
  ) %>%
  drop_na() %>%
  filter(age > 20)

# The original analysis sampled 40% of the records. A random seed was saved,
# but the rationale for the sampling fraction was not documented.
set.seed(123)
sample_age_content <- age_content %>%
  sample_frac(0.4)


# 4. Clean Korean highlight text ----------------------------------------------

remove_english_and_russian <- function(text) {
  str_replace_all(text, "[a-zA-Zа-яА-Я]", "")
}

remove_noise_characters <- function(text) {
  pattern <- "[-ㅋㅎㅠㅡㅜ\u4E00-\u9FFF]"
  str_replace_all(text, pattern, "")
}

remove_particles <- function(text) {
  str_replace_all(text, "\\s[은는이가을를과와\\s]", " ")
}

sample_age_content <- sample_age_content %>%
  mutate(
    content = str_replace_all(content, "[^[:alpha:]ㄱ-ㅎㅏ-ㅣ가-힣]", " "),
    content = str_squish(content),
    content = remove_english_and_russian(content),
    content = remove_noise_characters(content),
    content = remove_particles(content),
    content = str_squish(content)
  )


# 5. Extract nouns and assign age groups --------------------------------------

noun_tokenizer <- function(text) {
  words <- unlist(extractNoun(text))
  words <- setdiff(words, c("교보", "교보에서", "을", "를", "은", "는", "이", "가"))
  paste(words, collapse = " ")
}

sample_age_content <- sample_age_content %>%
  mutate(
    age_group = case_when(
      age >= 20 & age < 30 ~ "20대",
      age >= 30 & age < 40 ~ "30대",
      age >= 40 & age < 50 ~ "40대",
      age >= 50 ~ "50대 이상",
      TRUE ~ NA_character_
    ),
    nouns = vapply(content, noun_tokenizer, character(1))
  )

tokens <- sample_age_content %>%
  unnest_tokens(word, nouns) %>%
  filter(nchar(word) > 1)


# 6. Calculate age-group TF-IDF -----------------------------------------------

word_tfidf <- tokens %>%
  count(age_group, word, sort = TRUE) %>%
  bind_tf_idf(word, age_group, n) %>%
  arrange(desc(tf_idf))

top_words <- word_tfidf %>%
  group_by(age_group) %>%
  slice_max(tf_idf, n = 10, with_ties = TRUE) %>%
  ungroup()

ggplot(
  top_words,
  aes(
    x = reorder_within(word, tf_idf, age_group),
    y = tf_idf,
    fill = age_group
  )
) +
  geom_col(show.legend = FALSE) +
  coord_flip() +
  facet_wrap(~age_group, scales = "free", ncol = 2) +
  scale_x_reordered() +
  labs(x = NULL, y = "TF-IDF", title = "연령대별 특징적 스크랩 단어")


# 7. Retrieve highlights containing each group's leading term -----------------

top_tfidf_words <- word_tfidf %>%
  group_by(age_group) %>%
  slice_max(tf_idf, n = 1, with_ties = TRUE) %>%
  ungroup() %>%
  select(age_group, word)

get_top_word_examples <- function(target_age_group, top_word, data, n = 3) {
  candidates <- data %>%
    filter(.data$age_group == .env$target_age_group) %>%
    filter(str_detect(.data$content, fixed(.env$top_word)))

  candidates %>%
    slice_sample(n = min(n, nrow(candidates))) %>%
    select(
      `추천 도서` = book_title,
      `추천 스크랩 문구` = content,
      `페이지` = page
    )
}

# KNOWN DIFFERENCE FROM THE ORIGINAL SUBMISSION:
# The original helper used `age_group == age_group`, causing the argument to
# shadow the column name. The expression above makes the intended group filter
# explicit. Its effect on the historical results cannot be measured without
# the original data.

group_examples <- top_tfidf_words %>%
  group_by(age_group) %>%
  group_map(
    ~get_top_word_examples(
      target_age_group = .y$age_group,
      top_word = .x$word[[1]],
      data = sample_age_content
    ),
    .keep = TRUE
  )


# 8. Interpretation boundary --------------------------------------------------
#
# This workflow identified words that were distinctive within broad age
# segments. It did not estimate an individual user's preference. The historical
# findings should therefore be read as exploratory group-level observations,
# not as validated demographic traits or a personalized recommender.
