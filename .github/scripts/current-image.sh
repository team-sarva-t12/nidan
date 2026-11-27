#!/usr/bin/env bash
# Print CONTAINER_IMAGE=<linuxFxVersion of the Nidan Web App> for infra.yml, so applying infrastructure keeps
# whatever image deploy.yml last deployed. Before the Web App exists, the Bicep default (a placeholder) is used.
set -euo pipefail
app=$(az webapp list --resource-group "$RG" --query "[?starts_with(name, 'app-nidan-')].name | [0]" -o tsv 2>/dev/null || true)
if [ -n "$app" ]; then
  image=$(az webapp config show --resource-group "$RG" --name "$app" --query linuxFxVersion -o tsv)
fi
echo "CONTAINER_IMAGE=${image:-DOCKER|mcr.microsoft.com/azuredocs/aci-helloworld:latest}"
