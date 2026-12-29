from django.urls import path

from . import views

app_name = 'ml_engine'

urlpatterns = [
    path('', views.ml_dashboard, name='dashboard'),
    path('train/', views.ml_train, name='train'),
    path('predict/', views.ml_predict_json, name='predict'),
    path('anomalies/', views.ml_anomalies_json, name='anomalies'),
    path('models/versions/', views.ml_versions_json, name='versions'),
    path('models/rollback/', views.ml_rollback, name='rollback'),
    path('models/retire/', views.ml_retire, name='retire'),
]
