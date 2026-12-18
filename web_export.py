import base64
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import ParameterGrid


def png(data):
    return base64.b64encode(data).decode('ascii')


def chart(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', bbox_inches='tight')
    plt.close(fig)
    return png(buffer.getvalue())


def make_report(final_results, tuning_df, params, y_test, predictions):
    report = {}
    settings = tuning_df.set_index('Model')['Best Parameters']
    for name, row in final_results.set_index('Model').iterrows():
        matrix = confusion_matrix(y_test, predictions[name])
        report[name] = dict(
            cv_accuracy=row['CV Accuracy'], cv_accuracy_sd=row['CV Accuracy Std'],
            cv_f1=row['CV F1'], cv_f1_sd=row['CV F1 Std'], combined=row['Combined CV Score'],
            test_accuracy=row['Accuracy'], test_precision=row['Precision'],
            test_recall=row['Recall'], test_f1=row['F1-score'], test_auc=row['AUC'],
            configurations=len(ParameterGrid(params[name])),
            parameters=settings.at[name],
            counts=dict(zip(['TN', 'FP', 'FN', 'TP'], matrix.ravel().tolist()))
        )
    return report


def make_figures(report, y_test, predictions, curves, final_results, overfitting_df):
    figures = {}
    for key in ['distribution_lead_time', 'rate_arrival_date_month',
                'rate_deposit_type', 'correlation_matrix']:
        figures[key] = png(Path('outputs/plots', key + '.png').read_bytes())

    combined, axis = plt.subplots()
    for name in report:
        key = name.replace(' ', '_')
        matrix = confusion_matrix(y_test, predictions[name])
        display_cm = ConfusionMatrixDisplay(matrix, display_labels=['Kept', 'Canceled'])
        figures[key + '_matrix'] = chart(display_cm.plot(cmap='Blues').figure_)

        fpr, tpr, _ = curves[name]
        axis.plot(fpr, tpr, label=name)
        fig, ax = plt.subplots()
        ax.plot(fpr, tpr)
        ax.plot([0, 1], [0, 1], 'k--')
        ax.set(xlabel='False positive rate', ylabel='True positive rate', title=name)
        figures[key + '_roc'] = chart(fig)

    axis.legend()
    axis.set(xlabel='False positive rate', ylabel='True positive rate')
    figures['roc_all'] = chart(combined)

    comparison = overfitting_df.set_index('Model')[['Train Accuracy', 'CV Accuracy']].copy()
    comparison['Test Accuracy'] = final_results.set_index('Model')['Accuracy']
    figures['generalization'] = chart(comparison.plot.bar(rot=20, ylim=(0, 1)).figure)
    return figures


def save_rf_search(scores):
    results = scores[[
        'params', 'mean_test_accuracy', 'mean_test_f1',
        'mean_train_accuracy', 'Combined CV Score'
    ]].copy()
    results['Accuracy Gap'] = results['mean_train_accuracy'] - results['mean_test_accuracy']
    results = results.sort_values('Combined CV Score', ascending=False)
    results.to_csv('outputs/random_forest_cv_results.csv', index=False)


def export_web_results(final_results, tuning_df, overfitting_df, params,
                       y_test, predictions, curves, importance, rf_scores):
    report = make_report(final_results, tuning_df, params, y_test, predictions)
    figures = make_figures(report, y_test, predictions, curves, final_results, overfitting_df)
    study = dict(models=report, figures=figures,
                 importance=importance.head(12).rename(columns=str.lower).to_dict('records'))
    Path('models').mkdir(exist_ok=True)
    Path('models/study.json').write_text(json.dumps(study, allow_nan=False), encoding='utf-8')
    save_rf_search(rf_scores)
