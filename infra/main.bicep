// Nidan production infrastructure: one resource group in Central India.
// Deployed only through .github/workflows/infra.yml (preview with what-if, then apply after approval).
// Secrets are never parameters: their values are entered in Key Vault in the Azure portal, and the Web App
// reads them through Key Vault references. See README "Deploying to Azure" for the one-time setup.

targetScope = 'resourceGroup'

@description('Azure region for every resource.')
param location string = resourceGroup().location

@description('Environment name used in resource names and tags.')
param env string = 'prod'

@description('Suffix that makes the globally unique names (storage, registry, Key Vault, Web App) unique.')
@minLength(4)
@maxLength(6)
param nameSuffix string = substring(uniqueString(resourceGroup().id), 0, 5)

@description('Container the Web App runs (linuxFxVersion). infra.yml passes the one already running, so applying infrastructure never changes the deployed version; deploy.yml changes it.')
param containerImage string = 'DOCKER|mcr.microsoft.com/azuredocs/aci-helloworld:latest'

@description('Client (application) ID of the nidan-web app registration (sign-in). Empty until rollout phase 4: sign-in is then not configured, and Nidan refuses every request except /health.')
param authClientId string = ''

@description('Object ID of the gh-nidan-deploy service principal (CI build, deploy and data seeding).')
param deployPrincipalId string

@description('Object ID of the project owner, who enters and rotates Key Vault secrets.')
param ownerPrincipalId string

@description('E-mail addresses that receive budget alerts.')
param budgetContactEmails array

@description('Monthly budget, in the billing currency of the subscription (INR for an Indian billing account).')
param budgetAmount int = 3500

@description('First day of the month the budget starts (YYYY-MM-01). It cannot be changed after the budget exists.')
param budgetStartDate string

@description('Log Analytics daily ingestion cap in GB (a string, because Bicep has no decimal literals).')
param logDailyCapGb string = '0.2'

@description('Enable POST /alert with the shared secret in Key Vault secret alert-webhook-token (decision D11: off until an alert source is connected). The secret must exist before this is turned on.')
param enableAlertWebhook bool = false

@description('Nidan settings that are neither secret nor account-specific (model, prompt, pricing, reviewed MCP tools).')
param nidanSettings object

@description('Azure Files share quota in GiB.')
param shareQuotaGb int = 10

var tags = {
  project: 'nidan'
  env: env
  owner: 'team-sarva-t12'
  'managed-by': 'bicep'
}
var storageName = 'stnidan${env}${nameSuffix}'
var acrName = 'acrnidan${env}${nameSuffix}'
var kvName = 'kv-nidan-${env}-${nameSuffix}'
var appName = 'app-nidan-${env}-${nameSuffix}'
var kvUri = 'https://${kvName}${environment().suffixes.keyvaultDns}/'

// Built-in role definition IDs (public, identical in every tenant).
var roles = {
  acrPull: '7f951dda-4ed3-4680-a7ca-43fe172d538d'
  acrPush: '8311e382-0749-4cb8-b61a-304f252e45ec'
  keyVaultSecretsUser: '4633458b-17de-408a-b874-0445c86b69e6' // gitleaks:allow (public built-in role ID)
  keyVaultSecretsOfficer: 'b86a8fe4-44ce-4948-aee5-eccb2c155cd7' // gitleaks:allow (public built-in role ID)
  websiteContributor: 'de139f84-1756-47ae-9be6-808fbbe84772'
  storageFileDataPrivilegedContributor: '69566ab7-960f-475b-8e7c-b3118f30c6bd'
  reader: 'acdd72a7-3385-48ef-bd42-f606fba81ae7'
}

// App setting -> Key Vault secret. Account-specific endpoints and user names live in Key Vault too, so no
// account detail is committed to Git. Every secret listed here must exist before the first Nidan deployment:
// an unresolved reference reaches the app as the literal reference text.
var keyVaultSettings = union({
  NIDAN_ANTHROPIC_API_KEY: 'anthropic-api-key'
  NIDAN_LANGFUSE_ENDPOINT: 'langfuse-endpoint'
  NIDAN_LANGFUSE_PUBLIC_KEY: 'langfuse-public-key'
  NIDAN_LANGFUSE_SECRET_KEY: 'langfuse-secret-key'
  OTEL_EXPORTER_OTLP_ENDPOINT: 'otlp-endpoint'
  OTEL_EXPORTER_OTLP_HEADERS: 'otlp-headers'
  NIDAN_PROMETHEUS_REMOTE_WRITE_URL: 'prom-remote-write-url'
  NIDAN_PROMETHEUS_REMOTE_WRITE_USERNAME: 'prom-remote-write-username'
  NIDAN_PROMETHEUS_REMOTE_WRITE_TOKEN: 'prom-remote-write-token'
  NIDAN_PROMETHEUS_READ_TOKEN: 'prom-read-token'
  NIDAN_SPLUNK_HEC_URL: 'splunk-hec-url'
  NIDAN_SPLUNK_HEC_TOKEN: 'splunk-hec-token'
  NIDAN_MCP_ENDPOINTS: 'mcp-endpoints'
  NIDAN_MCP_HEADERS: 'mcp-headers'
  MICROSOFT_PROVIDER_AUTHENTICATION_SECRET: 'nidan-web-client-secret'
}, enableAlertWebhook ? { NIDAN_ALERT_TOKEN: 'alert-webhook-token' } : {})

var platformSettings = {
  WEBSITES_PORT: '8000'
  WEBSITES_ENABLE_APP_SERVICE_STORAGE: 'false'
  WEBSITES_CONTAINER_START_TIME_LIMIT: '600'
  DOCKER_REGISTRY_SERVER_URL: 'https://${acr.properties.loginServer}'
}
var hostedSettings = {
  NIDAN_ENV_FILE: ''
  NIDAN_AUTH_MODE: 'appservice'
  NIDAN_OPERATOR_ROLE: 'Nidan.Operator'
  NIDAN_API_WORKERS: '2'
  NIDAN_LANGFUSE_ENVIRONMENT: 'production'
}
var secretReferences = toObject(items(keyVaultSettings), entry => entry.key,
  entry => '@Microsoft.KeyVault(SecretUri=${kvUri}secrets/${entry.value}/)')

// ---------------------------------------------------------------- logging

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: 'log-nidan-${env}'
  location: location
  tags: tags
  properties: {
    sku: {
      name: 'PerGB2018'
    }
    retentionInDays: 30
    workspaceCapping: {
      dailyQuotaGb: json(logDailyCapGb)
    }
  }
}

// ---------------------------------------------------------------- storage (Azure Files, mounted at /app/data)

resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: storageName
  location: location
  tags: tags
  sku: {
    name: 'Standard_LRS'
  }
  kind: 'StorageV2'
  properties: {
    accessTier: 'Hot'
    minimumTlsVersion: 'TLS1_2'
    supportsHttpsTrafficOnly: true
    allowBlobPublicAccess: false
    allowSharedKeyAccess: true // the App Service Azure Files mount authenticates with the account key
    publicNetworkAccess: 'Enabled'
  }
}

resource fileService 'Microsoft.Storage/storageAccounts/fileServices@2023-05-01' = {
  parent: storage
  name: 'default'
  properties: {
    shareDeleteRetentionPolicy: {
      enabled: true
      days: 7
    }
  }
}

resource share 'Microsoft.Storage/storageAccounts/fileServices/shares@2023-05-01' = {
  parent: fileService
  name: 'nidan-data'
  properties: {
    shareQuota: shareQuotaGb
    accessTier: 'Hot'
    enabledProtocols: 'SMB'
  }
}

// ---------------------------------------------------------------- container registry

resource acr 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: acrName
  location: location
  tags: tags
  sku: {
    name: 'Basic'
  }
  properties: {
    adminUserEnabled: false
  }
}

// Weekly clean-up: keep the 10 newest nidan images (Basic has no retention policy).
resource purgeTask 'Microsoft.ContainerRegistry/registries/tasks@2019-06-01-preview' = {
  parent: acr
  name: 'purge-nidan'
  location: location
  tags: tags
  properties: {
    status: 'Enabled'
    platform: {
      os: 'Linux'
      architecture: 'amd64'
    }
    agentConfiguration: {
      cpu: 2
    }
    timeout: 3600
    step: {
      type: 'EncodedTask'
      encodedTaskContent: base64('version: v1.1.0\nsteps:\n  - cmd: acr purge --filter \'nidan:.*\' --keep 10 --ago 0d --untagged\n    disableWorkingDirectoryOverride: true\n    timeout: 3600\n')
    }
    trigger: {
      timerTriggers: [
        {
          name: 'weekly'
          schedule: '0 3 * * 0'
          status: 'Enabled'
        }
      ]
    }
  }
}

// ---------------------------------------------------------------- Key Vault

resource kv 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: kvName
  location: location
  tags: tags
  properties: {
    tenantId: tenant().tenantId
    sku: {
      family: 'A'
      name: 'standard'
    }
    enableRbacAuthorization: true
    enableSoftDelete: true
    softDeleteRetentionInDays: 90
    enablePurgeProtection: true
    publicNetworkAccess: 'Enabled'
  }
}

// ---------------------------------------------------------------- App Service

resource plan 'Microsoft.Web/serverfarms@2023-12-01' = {
  name: 'asp-nidan-${env}'
  location: location
  tags: tags
  kind: 'linux'
  sku: {
    name: 'B2'
    tier: 'Basic'
    capacity: 1 // exactly one instance: investigation and replay jobs live in the app's memory
  }
  properties: {
    reserved: true
  }
}

resource app 'Microsoft.Web/sites@2023-12-01' = {
  name: appName
  location: location
  tags: tags
  kind: 'app,linux,container'
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    serverFarmId: plan.id
    httpsOnly: true
    clientAffinityEnabled: false
    publicNetworkAccess: 'Enabled'
    keyVaultReferenceIdentity: 'SystemAssigned'
    siteConfig: {
      linuxFxVersion: containerImage
      acrUseManagedIdentityCreds: true
      alwaysOn: true // without it the app unloads after 20 idle minutes and stops replays
      ftpsState: 'Disabled'
      minTlsVersion: '1.2'
      scmMinTlsVersion: '1.2'
      http20Enabled: true
      healthCheckPath: '/health'
      numberOfWorkers: 1
    }
  }
}

resource appSettings 'Microsoft.Web/sites/config@2023-12-01' = {
  parent: app
  name: 'appsettings'
  properties: union(platformSettings, hostedSettings, nidanSettings, secretReferences)
  dependsOn: [
    appKeyVaultReader
  ]
}

resource storageMount 'Microsoft.Web/sites/config@2023-12-01' = {
  parent: app
  name: 'azurestorageaccounts'
  properties: {
    'nidan-data': {
      type: 'AzureFiles'
      accountName: storage.name
      shareName: share.name
      mountPath: '/app/data'
      accessKey: storage.listKeys().keys[0].value
      protocol: 'Smb'
    }
  }
}

resource appLogs 'Microsoft.Web/sites/config@2023-12-01' = {
  parent: app
  name: 'logs'
  properties: {
    applicationLogs: {
      fileSystem: {
        level: 'Information'
      }
    }
    httpLogs: {
      fileSystem: {
        enabled: true
        retentionInDays: 3
        retentionInMb: 35
      }
    }
  }
}

resource ftpPublishing 'Microsoft.Web/sites/basicPublishingCredentialsPolicies@2023-12-01' = {
  parent: app
  name: 'ftp'
  properties: {
    allow: false
  }
}

resource scmPublishing 'Microsoft.Web/sites/basicPublishingCredentialsPolicies@2023-12-01' = {
  parent: app
  name: 'scm'
  properties: {
    allow: false
  }
}

// App Service Authentication (Entra ID). /health (platform and pipeline checks) and /alert (webhooks, which use
// their own shared secret) are the only paths reachable without signing in.
resource auth 'Microsoft.Web/sites/config@2023-12-01' = if (!empty(authClientId)) {
  parent: app
  name: 'authsettingsV2'
  properties: {
    platform: {
      enabled: true
    }
    globalValidation: {
      requireAuthentication: true
      unauthenticatedClientAction: 'RedirectToLoginPage'
      redirectToProvider: 'azureactivedirectory'
      excludedPaths: [
        '/health'
        '/alert'
      ]
    }
    identityProviders: {
      azureActiveDirectory: {
        enabled: true
        registration: {
          openIdIssuer: '${environment().authentication.loginEndpoint}${tenant().tenantId}/v2.0'
          clientId: authClientId
          clientSecretSettingName: 'MICROSOFT_PROVIDER_AUTHENTICATION_SECRET'
        }
        validation: {
          allowedAudiences: [
            'api://${authClientId}'
            authClientId
          ]
        }
      }
    }
    login: {
      tokenStore: {
        enabled: false
      }
    }
    httpSettings: {
      requireHttps: true
    }
  }
}

resource diagnostics 'Microsoft.Insights/diagnosticSettings@2021-05-01-preview' = {
  name: 'to-log-analytics'
  scope: app
  properties: {
    workspaceId: logs.id
    logs: [
      {
        category: 'AppServiceConsoleLogs'
        enabled: true
      }
      {
        category: 'AppServiceHTTPLogs'
        enabled: true
      }
    ]
  }
}

// ---------------------------------------------------------------- role assignments (least privilege)

resource appAcrPull 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(acr.id, app.id, roles.acrPull)
  scope: acr
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.acrPull)
    principalId: app.identity.principalId
    principalType: 'ServicePrincipal'
  }
}

resource appKeyVaultReader 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(kv.id, app.id, roles.keyVaultSecretsUser)
  scope: kv
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.keyVaultSecretsUser)
    principalId: app.identity.principalId
    principalType: 'ServicePrincipal'
  }
}

resource ownerKeyVaultOfficer 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(kv.id, ownerPrincipalId, roles.keyVaultSecretsOfficer)
  scope: kv
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.keyVaultSecretsOfficer)
    principalId: ownerPrincipalId
    principalType: 'User'
  }
}

resource deployAcrPush 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(acr.id, deployPrincipalId, roles.acrPush)
  scope: acr
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.acrPush)
    principalId: deployPrincipalId
    principalType: 'ServicePrincipal'
  }
}

resource deployWebsite 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(app.id, deployPrincipalId, roles.websiteContributor)
  scope: app
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.websiteContributor)
    principalId: deployPrincipalId
    principalType: 'ServicePrincipal'
  }
}

resource deployFiles 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storage.id, deployPrincipalId, roles.storageFileDataPrivilegedContributor)
  scope: storage
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions',
      roles.storageFileDataPrivilegedContributor)
    principalId: deployPrincipalId
    principalType: 'ServicePrincipal'
  }
}

resource deployReader 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(resourceGroup().id, deployPrincipalId, roles.reader)
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.reader)
    principalId: deployPrincipalId
    principalType: 'ServicePrincipal'
  }
}

// ---------------------------------------------------------------- budget

resource budget 'Microsoft.Consumption/budgets@2023-11-01' = {
  name: 'budget-nidan'
  properties: {
    category: 'Cost'
    amount: budgetAmount
    timeGrain: 'Monthly'
    timePeriod: {
      startDate: budgetStartDate
    }
    notifications: {
      actual50: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 50
        thresholdType: 'Actual'
        contactEmails: budgetContactEmails
      }
      actual80: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 80
        thresholdType: 'Actual'
        contactEmails: budgetContactEmails
      }
      actual100: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 100
        thresholdType: 'Actual'
        contactEmails: budgetContactEmails
      }
      forecast100: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 100
        thresholdType: 'Forecasted'
        contactEmails: budgetContactEmails
      }
    }
  }
}

// ---------------------------------------------------------------- outputs (shown in the infra.yml summary)

output appUrl string = 'https://${app.properties.defaultHostName}'
output appName string = app.name
output acrName string = acr.name
output storageAccount string = storage.name
output keyVaultName string = kv.name
output appOutboundIps string = app.properties.possibleOutboundIpAddresses
output signInConfigured bool = !empty(authClientId)
