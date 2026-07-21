# ==============================================================================
# Readers Book Discovery Analysis
# Script 02: Book-club Candidate Analysis
# ==============================================================================
#
# Original project: 2023-1 Data Prediction Model course project
#
# Archive status:
#   The source datasets and serialized intermediate objects are no longer
#   available. This script is a readable map of the preserved analysis rather
#   than a runnable or newly validated pipeline.
#
# Expected inputs included:
#   01_user.xlsx, 02_user_cat.xlsx, 04_user_book.xlsx, 05_book.xlsx,
#   06_book_cat.xlsx, 07_cat.xlsx, 08_scrap.xlsx, book_bookclub.xlsx,
#   Kyobo_ALL.csv, lab_topic.csv, genre.RData, genre_pos.RData and lab_models.RData
#
# No missing metrics or model outputs have been recreated. The untouched
# submission is available in archive/original/.
# ==============================================================================

# 1. Dependencies --------------------------------------------------------------

library(readr)
library(readxl)
library(dplyr)
library(tidyr)
library(stringr)
library(tidytext)
library(KoNLP)
library(tm)
library(topicmodels)
library(ldatuning)
library(caret)
library(glmnet)
library(pROC)


# 2. Load original tables ------------------------------------------------------

user_cat <- read_excel("02_user_cat.xlsx")
user_book <- read_excel("04_user_book.xlsx")
book <- read_excel("05_book.xlsx")
book_cat <- read_excel("06_book_cat.xlsx")
category <- read_excel("07_cat.xlsx")
scrap <- read_excel("08_scrap.xlsx")
book_club_source <- read_excel("book_bookclub.xlsx")


# 3. Build book-level features -------------------------------------------------

category_text <- book_cat %>%
  inner_join(category, by = "book_category_id") %>%
  transmute(
    book_id,
    category_path = paste(name, depth_1, depth_2, depth_3, depth_4, depth_5, sep = "/")
  ) %>%
  group_by(book_id) %>%
  summarise(category_text = paste(category_path, collapse = "/"), .groups = "drop") %>%
  mutate(
    category_text = str_replace_all(category_text, "/NA", ""),
    category_text = str_replace_all(category_text, ">", ""),
    category_text = str_replace_all(category_text, "/", " ")
  )

book_features <- book %>%
  filter(!str_detect(title, "[a-zA-Z]")) %>%
  rename(book_id = id) %>%
  add_count(publisher, name = "publisher_num") %>%
  inner_join(category_text, by = "book_id") %>%
  select(book_id, page, category_text, publisher_num)

reading_status <- user_book %>%
  count(book_id, read_status, name = "status_count") %>%
  group_by(book_id) %>%
  mutate(status_ratio = status_count / sum(status_count)) %>%
  ungroup() %>%
  select(book_id, read_status, status_ratio) %>%
  pivot_wider(
    names_from = read_status,
    values_from = status_ratio,
    values_fill = 0
  )

book_engagement <- user_book %>%
  group_by(book_id) %>%
  summarise(
    count_user = n_distinct(user_id),
    avg_rate = mean(rate[!is.na(rate) & rate > 0]),
    book_rating_user = n_distinct(user_id[!is.na(rate) & rate > 0]),
    .groups = "drop"
  )

scrap_counts <- scrap %>%
  group_by(book_id) %>%
  summarise(scrap_num = n_distinct(content), .groups = "drop")

readers_book <- book_features %>%
  inner_join(reading_status, by = "book_id") %>%
  inner_join(book_engagement, by = "book_id") %>%
  left_join(scrap_counts, by = "book_id") %>%
  mutate(scrap_num = replace_na(scrap_num, 0))


# 4. Convert category text into LDA topics ------------------------------------

genre <- category_text %>%
  transmute(
    id = book_id,
    category_text = category_text %>%
      str_replace_all("[^가-힣]", " ") %>%
      str_squish()
  )

genre_tokens <- genre %>%
  unnest_tokens(
    output = word,
    input = category_text,
    token = extractNoun,
    drop = FALSE
  ) %>%
  filter(str_count(word) > 1)

# The original workflow removed terms appearing more than 9,000 times. The
# rationale and sensitivity analysis were not preserved.
topic_input <- genre_tokens %>%
  add_count(word) %>%
  filter(n <= 9000) %>%
  count(id, word, sort = TRUE) %>%
  cast_dtm(document = id, term = word, value = n)

# The submitted analysis used 130 topics after exploring a range from 50 to
# 180. The stored tuning output is missing, so that selection cannot be checked.
set.seed(223)
lda_model <- LDA(topic_input, k = 130, method = "Gibbs")

document_topics <- tidy(lda_model, matrix = "gamma") %>%
  group_by(document) %>%
  slice_max(gamma, n = 1, with_ties = FALSE) %>%
  ungroup() %>%
  transmute(book_id = as.integer(document), topic)


# 5. Map topics to reader interests -------------------------------------------

# `lab_topic.csv` contained a manual mapping from LDA topics to the app's user
# interest categories. That mapping file no longer exists in the repository.
topic_labels <- read_csv("lab_topic.csv", show_col_types = FALSE) %>%
  select(topic, user_cate) %>%
  drop_na() %>%
  rename(label = user_cate)

book_interest_labels <- document_topics %>%
  inner_join(topic_labels, by = "topic")


# 6. Construct the historical target label -----------------------------------

book_club_ids <- book_club_source %>%
  transmute(book_id = .[[1]])

kyobo_source <- read_csv("Kyobo_ALL.csv", show_col_types = FALSE)
kyobo_ids <- kyobo_source %>%
  inner_join(book, by = "isbn13") %>%
  distinct(id) %>%
  transmute(book_id = id)

selected_ids <- bind_rows(book_club_ids, kyobo_ids) %>%
  distinct(book_id) %>%
  mutate(selected = 1L)

model_data <- readers_book %>%
  left_join(selected_ids, by = "book_id") %>%
  mutate(
    selected = replace_na(selected, 0L),
    selected = factor(selected)
  ) %>%
  drop_na()

# INTERPRETATION NOTE:
# The label above represents inclusion in existing Book Club or Kyobo source
# lists. It is not a direct measure of an individual reader's preference,
# satisfaction, click, save, or completion behavior.


# 7. Fit the preserved logistic-regression specification ----------------------

set.seed(123)
split_index <- createDataPartition(model_data$selected, p = 0.8, list = FALSE)
train_set <- model_data[split_index, ]
test_set <- model_data[-split_index, ]

candidate_model <- glm(
  selected ~ page +
    READ_STATUS_BEFORE + READ_STATUS_ING + READ_STATUS_DONE + READ_STATUS_PAUSE +
    count_user + avg_rate + book_rating_user + scrap_num + publisher_num,
  family = binomial,
  data = train_set
)

candidate_score <- predict(candidate_model, newdata = test_set, type = "response")


# 8. Historical evaluation code ----------------------------------------------

roc_object <- roc(test_set$selected, candidate_score)
predicted_class <- factor(ifelse(candidate_score > 0.5, 1, 0))
confusion <- confusionMatrix(predicted_class, test_set$selected)

evaluation <- c(
  precision = confusion$byClass["Pos Pred Value"],
  recall = confusion$byClass["Sensitivity"],
  specificity = confusion$byClass["Specificity"],
  accuracy = confusion$overall["Accuracy"]
)

# The numerical values produced by this section were not preserved. The README
# records only that specificity was considered low.


# 9. Rank candidates within a selected interest -------------------------------

rank_interest_candidates <- function(target_label, model, feature_data) {
  candidates <- feature_data %>%
    inner_join(book_interest_labels, by = "book_id") %>%
    filter(.data$label == .env$target_label) %>%
    distinct(book_id, .keep_all = TRUE)

  candidates %>%
    mutate(candidate_score = predict(model, newdata = candidates, type = "response")) %>%
    arrange(desc(candidate_score)) %>%
    slice_head(n = 10)
}


# 10. Interpretation boundary -------------------------------------------------
#
# This model is best described as a classifier for books resembling existing
# curated selections. The archived code does not establish that its rankings
# improved user satisfaction or constituted a validated personalized
# recommender. Manual topic mapping, popularity bias, class construction and
# the missing evaluation outputs further limit the historical conclusions.
