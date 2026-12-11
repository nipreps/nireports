Quickstart
==========
To assemble an HTML report from existing reportlets, provide the source
and output directories and a BIDS subject label:

.. code-block:: console

   python -m nireports.cli reportlets reports --subject sub-01

The default configuration expects a subject label. Pass ``--bootstrap-file``
to use a different YAML layout, and use ``--help`` to list the available
options.
