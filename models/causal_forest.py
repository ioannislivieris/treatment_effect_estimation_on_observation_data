import numpy as np
from econml.dml import CausalForestDML
from sklearn.ensemble import RandomForestClassifier


class Causal_Forest:
    """
    Causal Forest for causal effect estimation (econml.dml.CausalForestDML).

    The causal forest (Athey, Tibshirani and Wager, 2019) is fitted on the
    residuals of the R-learner / Robinson decomposition

        E[Y | X, T] = m(x) + (T - e(x)) * tau(x),

    where m(x) = E[Y | X] and e(x) = E[T | X] are cross-fitted nuisance models
    (econml's model_y and model_t) and tau(x) is estimated by the forest.

    The forest returns tau(x) only. Potential outcomes are recovered from the
    same decomposition, exactly as grf does when it forms AIPW scores
    (grf, get_scores.causal_forest):

        y_0_hat = m_hat(x) - e_hat(x) * tau_hat(x)
        y_1_hat = m_hat(x) + (1 - e_hat(x)) * tau_hat(x)

    so that y_1_hat - y_0_hat = tau_hat(x). m_hat and e_hat at a new x are
    the averages of the fold-specific nuisance models fitted by econml.
    """

    def __init__(self, propensity_model=None, **cf_params):
        """
        Initialize the Causal Forest.

        Parameters
        ----------
        propensity_model : object, optional
            A scikit-learn compatible classifier used to estimate the
            propensity scores returned by predict (the pipeline's common
            propensity model). It is not used inside the forest.
        **cf_params
            Keyword arguments of econml.dml.CausalForestDML; omitted
            arguments keep the library defaults.
        """
        # Causal forest with its own cross-fitted nuisance models
        self.model = CausalForestDML(**cf_params)

        # Initialize propensity score model (defaults to a balanced random forest)
        self.propensity_model = (
            propensity_model if propensity_model is not None
            else RandomForestClassifier(
                n_estimators=100,
                max_depth=3,
                class_weight='balanced',
                n_jobs=-1,
                random_state=42,
            )
        )

    def fit(self, X:np.ndarray=None, T:np.ndarray=None, Y:np.ndarray=None):
        """
        Fit the causal forest and the propensity model.

        Parameters
        ----------
        X : array-like
            Feature matrix of shape (n_samples, n_features).
        T : array-like
            Binary treatment indicator of shape (n_samples,).
        Y : array-like
            Outcome variable of shape (n_samples,).
        """

        # Train causal forest (nuisances m(x), e(x) are cross-fitted inside)
        self.model.fit(Y, T, X=X)

        # Fit propensity model on the original feature space
        self.propensity_model.fit(X, T)
        print("Causal Forest fitted successfully.")

    def _m_hat(self, X):
        """m_hat(x) = E[Y | X]: average of econml's fold-specific model_y."""
        models = [mdl for mdls in self.model.models_y for mdl in mdls]
        return np.mean([np.ravel(mdl.predict(X)) for mdl in models], axis=0)

    def _e_hat(self, X):
        """e_hat(x) = E[T | X]: average of econml's fold-specific model_t."""
        models = [mdl for mdls in self.model.models_t for mdl in mdls]
        if self.model.discrete_treatment:
            preds = [mdl.predict_proba(X)[:, 1] for mdl in models]
        else:
            preds = [np.ravel(mdl.predict(X)) for mdl in models]
        return np.mean(preds, axis=0)

    def predict(self, X):
        """
        Predict potential outcomes and propensity scores.

        Parameters
        ----------
        X : array-like
            Feature matrix of shape (n_samples, n_features).

        Returns
        -------
        dict
            Dictionary containing:
            - 'y_0_hat': Predicted outcome under control.
            - 'y_1_hat': Predicted outcome under treatment.
            - 'propensity_score': Estimated probability of treatment assignment, P(T=1|X).
        """

        # Treatment effect from the forest and nuisances from the first stage
        tau_hat = np.ravel(self.model.effect(X))
        m_hat = self._m_hat(X)
        e_hat = self._e_hat(X)

        # Potential outcomes from the Robinson decomposition
        y_0_hat = m_hat - e_hat * tau_hat
        y_1_hat = m_hat + (1 - e_hat) * tau_hat

        return {
            'y_0_hat': y_0_hat,  # Outcome if untreated
            'y_1_hat': y_1_hat,  # Outcome if treated
            'propensity_score': self.propensity_model.predict_proba(X)[:, 1]
        }
