"""
URL configuration for config project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/6.1/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import include, path
from django.conf import settings
from django.conf.urls.static import static

from allauth.account.views import LoginView, SignupView

from accounts.forms import HealthIQSignupForm
from .health import health_check


urlpatterns = [
    path('healthz/', health_check, name='health-check'),
    path('admin/', admin.site.urls),
    path(
        'accounts/login/',
        LoginView.as_view(template_name='accounts/login.html'),
        name='login',
    ),
    path(
        'accounts/signup/',
        SignupView.as_view(
            template_name='accounts/signup.html',
            form_class=HealthIQSignupForm,
        ),
        name='signup',
    ),
    path('', include('accounts.urls')),
    path('health-profile/', include('health_profiles.urls')),
    path('health-records/', include('health_records.urls')),
    path('health-reports/', include('report_analyzer.urls')),
    path('ml/', include('ml_engine.urls')),
    path('insights/', include('ai_engine.urls')),
    path('accounts/', include('allauth.account.urls')),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

handler400 = 'config.views.bad_request'
handler403 = 'config.views.permission_denied'
handler404 = 'config.views.page_not_found'
handler500 = 'config.views.server_error'
