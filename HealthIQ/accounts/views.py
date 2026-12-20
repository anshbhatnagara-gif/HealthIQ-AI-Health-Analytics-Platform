from django.contrib.auth import logout
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.shortcuts import redirect, render
from django.views.decorators.http import require_POST

from allauth.account.models import EmailAddress

from .forms import ProfileEditForm


@login_required
def dashboard(request):
    return render(request, 'dashboard.html')


@require_POST
def logout_view(request):
    logout(request)
    return redirect('login')


@login_required
@require_POST
def resend_verification(request):
    email_address = (
        EmailAddress.objects.filter(user=request.user, verified=False)
        .order_by('-primary', '-id')
        .first()
    )
    if email_address:
        email_address.send_confirmation(request, signup=True)
        messages.success(request, 'A new verification email has been sent.')
    else:
        messages.info(request, 'Your email address is already verified.')
    return redirect('account_email_verification_sent')


def verification_success(request):
    return render(request, 'accounts/verification_success.html')


@login_required
def profile(request):
    email_address = (
        EmailAddress.objects.filter(user=request.user)
        .order_by('-primary', '-id')
        .first()
    )
    return render(
        request,
        'accounts/profile.html',
        {
            'profile_email': email_address.email if email_address else request.user.email,
            'email_verified': bool(email_address and email_address.verified),
        },
    )


@login_required
def edit_profile(request):
    if request.method == 'POST':
        form = ProfileEditForm(
            request.POST,
            request.FILES,
            instance=request.user,
        )
        if form.is_valid():
            old_photo = request.user.profile_photo
            updated_user = form.save()
            if (
                old_photo
                and updated_user.profile_photo
                and old_photo.name != updated_user.profile_photo.name
                and old_photo.storage
            ):
                old_photo.delete(save=False)
            messages.success(request, 'Your profile was updated.')
            return redirect('accounts:profile')
    else:
        form = ProfileEditForm(instance=request.user)

    return render(request, 'accounts/edit_profile.html', {'form': form})


@login_required
def account_settings(request):
    email_address = (
        EmailAddress.objects.filter(user=request.user)
        .order_by('-primary', '-id')
        .first()
    )
    return render(
        request,
        'accounts/account_settings.html',
        {
            'profile_email': email_address.email if email_address else request.user.email,
            'email_verified': bool(email_address and email_address.verified),
        },
    )
