<script>
var timestamp = Date.now()

function read_form() {
    var ds = "{{ metadata.dataset }}";
    var sub = "{{ metadata.filename }}";

    var artifacts = [];
    {% if config.components.artifacts %}
    $('#{{ config.components.artifacts.id }}-group input:checked').each(function() {
        artifacts.push($(this).attr('name'));
    });
    {% endif %}

    var rating = $('#{{ config.components.slider.id }}').val();
    var payload = {
        'dataset': ds,
        'subject': sub,
        'rating': rating,
        {% if config.components.artifacts %}
        'artifacts': artifacts,
        {% endif %}
        'time_sec': (Date.now() - timestamp) / 1000,
        'confidence': $('#{{ config.components.extra.id }}-confidence').val(),
        'comments': $('#{{ config.components.extra.id }}-comments').val()
    };

    var file = new Blob([JSON.stringify(payload)], {type: 'text/json'});
    $('#{{ config.components.actions[0].id }}').attr('href', URL.createObjectURL(file));
    $('#{{ config.components.actions[0].id }}').attr('download', payload['dataset'] + "_" + payload['subject'] + ".json");
    return payload
};

function toggle_rating() {
    if ($('#{{ config.id }}-menu').hasClass('d-none')) {
        $('#{{ config.id }}-menu').removeClass('d-none');
        $('#{{ config.id }}-toggler').prop('checked', true);
    } else {
        $('#{{ config.id }}-menu').addClass('d-none');
        $('#{{ config.id }}-toggler').prop('checked', false);
    }
};

$(window).on('load',function(){
    {% if config.components.actions[1] %}
    var authorization = $('#{{ config.components.actions[1].id }}').val()
    if (authorization.includes("secret_token")) {
        $('#{{ config.components.actions[1].id }}').addClass('d-none');
    };
    {% endif %}
    timestamp = Date.now();
});

</script>
<style type="text/css">
/* The slider itself */
.slider {
  -webkit-appearance: none;  /* Override default CSS styles */
  appearance: none;
  margin-bottom: 16px; /* Keep the focus outline clear of the option labels. */
  scroll-margin-block: 16px;
  margin-left: 10%;
  width: 80%;
  min-width: 32px; /* Keep the 25px thumb on the track in narrow panels. */
  height: 5px; /* Specified height */
  color: #052c65;
  background: #818990;
  transition: background-color .2s;
}

.slider:hover {
  background: #77818a;
}

.slider:focus-visible {
  outline: 2px solid currentColor;
  outline-offset: 12px;
}

@media (forced-colors: active) {
  .slider, .slider:hover {
    /* Use the system foreground for both shapes so the track stays visible. */
    forced-color-adjust: none;
    color: CanvasText;
    background: CanvasText;
  }
}

/* Draw the triangle without clipping the 25px drag target. Fall back to a solid thumb. */
@supports (background: conic-gradient(black, white)) {
  .slider {
    --slider-thumb: conic-gradient(
      from -31deg at bottom, transparent, currentColor 2deg 60deg, transparent 62deg
    ) 0 3px / 24px 21px no-repeat;
  }
}

.slider::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 25px;
  height: 25px;
  border: 0;
  background: var(--slider-thumb, currentColor);
  cursor: pointer;
  z-index: 2000 !important;
}

.slider::-moz-range-thumb {
  width: 25px;
  height: 25px;
  border: 0;
  background: var(--slider-thumb, currentColor);
  cursor: pointer;
  z-index: 2000 !important;
}

</style>
