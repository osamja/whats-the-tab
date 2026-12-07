from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("transcribeapp", "0012_alter_audiomidi_status")]
    operations = [
        migrations.AddField(
            model_name="audiomidi",
            name="progress_token",
            field=models.UUIDField(editable=False, null=True, unique=True),
        ),
    ]
