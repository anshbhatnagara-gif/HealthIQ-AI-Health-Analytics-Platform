from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import redirect, render

from .forms import HealthProfileForm
from .models import HealthProfile


@login_required
def health_profile(request):
    profile, _ = HealthProfile.objects.get_or_create(user=request.user)
    return render(
        request,
        'health_profiles/health_profile.html',
        {'profile': profile},
    )


@login_required
def edit_health_profile(request):
    profile, _ = HealthProfile.objects.get_or_create(user=request.user)
    if request.method == 'POST':
        form = HealthProfileForm(request.POST, instance=profile)
        if form.is_valid():
            form.save()
            messages.success(request, 'Your health profile was updated.')
            return redirect('health_profiles:detail')
    else:
        form = HealthProfileForm(instance=profile)
    return render(
        request,
        'health_profiles/edit_health_profile.html',
        {'form': form, 'profile': profile},
    )
