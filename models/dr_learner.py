import numpy as np
from econml.dr import DRLearner
from sklearn.ensemble import RandomForestClassifier


class DR_Learner:
    """
    DR-Learner for causal effect estimation (econml.dr.DRLearner).

    The DR-learner (Kennedy, 2023) fits, with cross-fitting, an outcome
    regression mu_t(x) = E[Y | X, T = t] (econml's model_regression) and a
    propensity model e(x) (econml's model_propensity), forms the doubly
    robust (AIPW) pseudo-outcomes and regresses them on X (model_final).

    predict returns the DR-learner's effect estimate tau_hat(x) (the
    final-stage regression), which the pipeline uses for the policy, RATE
    and subgroups. The potential outcomes returned by predict are the first-stage outcome
    regressions mu_0(x), mu_1(x), evaluated by setting the treatment to 0
    and to 1; at a new x they are the averages of econml's fold-specific
    model_regression fits.
    """

    def __init__(self, propensity_model=None, **dr_params):
        """
        Initialize the DR-Learner.

        Parameters
        ----------
        propensity_model : object, optional
            A scikit-learn compatible classifier used to estimate the
            propensity scores returned by predict (the pipeline's common
            propensity model). It is not used inside the DR-learner.
        **dr_params
            Keyword arguments of econml.dr.DRLearner; omitted arguments keep
            the library defaults.
        """
        # DR-learner with its own cross-fitted nuisance models
        self.model = DRLearner(**dr_params)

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
        Fit the DR-learner and the propensity model.

        Parameters
        ----------
        X : array-like
            Feature matrix of shape (n_samples, n_features).
        T : array-like
            Binary treatment indicator of shape (n_samples,).
        Y : array-like
            Outcome variable of shape (n_samples,).
        """

        # Train DR-learner (nuisances are cross-fitted inside)
        self.model.fit(Y, T, X=X)

        # Fit propensity model on the original feature space
        self.propensity_model.fit(X, T)
        print("DR-Learner fitted successfully.")

    def _mu_hat(self, X, t):
        """mu_t(x): average of econml's fold-specific model_regression.

        econml fits model_regression on [X, one-hot(T)] with the control
        category dropped, so for a binary treatment the last column is T.
        """
        n = X.shape[0]
        XT = np.column_stack([X, np.full(n, float(t))])
        models = [mdl for mdls in self.model.models_regression for mdl in mdls]
        return np.mean([np.ravel(mdl.predict(XT)) for mdl in models], axis=0)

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
            - 'tau_hat': DR-learner effect (final-stage regression).
            - 'propensity_score': Estimated probability of treatment assignment, P(T=1|X).
        """

        return {
            'y_0_hat': self._mu_hat(X, 0),  # Outcome if untreated
            'y_1_hat': self._mu_hat(X, 1),  # Outcome if treated
            'tau_hat': np.ravel(self.model.effect(X)),  # DR-learner effect
            'propensity_score': self.propensity_model.predict_proba(X)[:, 1]
        }
