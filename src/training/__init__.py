"""Price prediction models, one folder per family of algorithms.

    training/linear_regression/   bag of words + Linear Regression, Random Forest, XGBoost
    (next: training/neural_network/, then LLMs)

Every model is a predictor: model(item) -> price in dollars, so hub.evaluate.evaluate(model, test) scores
them all the same way. Each family folder has a training_lab.ipynb that shows the inputs, the training and
the outputs step by step.
"""
