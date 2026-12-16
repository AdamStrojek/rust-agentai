use heck::ToUpperCamelCase;
use proc_macro::TokenStream;
use proc_macro2::{Span, TokenStream as TokenStream2};
use quote::{ToTokens, quote};
use std::collections::HashSet;
use syn::{
    Error, Expr, FnArg, Ident, ImplItem, ItemImpl, Lit, Meta, MetaNameValue, Pat, parse_macro_input,
};

/// # Macro for Generating `ToolBox` Implementations
///
/// The `#[toolbox]` attribute macro streamlines the process of implementing the `ToolBox` trait
/// for a given struct. By applying this macro to an `impl` block, you can designate specific
/// methods as "tools" that are discoverable and callable.
///
/// This macro handles the following:
/// - **Tool Definition**: It automatically generates metadata for each tool, including its name,
///   description, and a JSON schema for its parameters.
/// - **Dispatch Logic**: It creates the necessary logic to dispatch calls to the appropriate tool method.
///
/// ## Prerequisites
///
/// Ensure your `Cargo.toml` includes the following dependencies:
///
/// ```toml
/// serde = { version = "1.0", features = ["derive"] }
/// serde_json = "1.0"
/// schemars = { version = "1.2", features = ["derive"] }
/// async-trait = "0.1"
/// ```
///
/// You must also import the necessary components from the `agentai::tool` module:
///
/// ```ignore
/// use agentai::tool::{Tool, ToolBox, ToolError, toolbox};
/// ```
///
/// ## Usage Guide
///
/// ### 1. Defining Your ToolBox Struct
///
/// First, define a struct that will serve as your `ToolBox`. This struct can hold state,
/// such as API keys or a shared HTTP client, which can be accessed by your tools.
///
/// The `impl` block for this struct must be annotated with `#[toolbox]`.
///
/// ```ignore
/// struct MyToolBox {
///     api_key: String,
/// }
///
/// #[toolbox]
/// impl MyToolBox {
///     pub fn new(api_key: String) -> Self {
///         Self { api_key }
///     }
///
///     // Tool methods will be defined here
/// }
/// ```
///
/// ### 2. Exposing Methods as Tools with `#[tool]`
///
/// To expose a method as a tool, annotate it with the `#[tool]` attribute. This attribute is a marker
/// and does not need to be imported. Both synchronous and asynchronous methods are supported.
///
/// #### 2.1. Default Behavior
///
/// - **Tool Name**: The tool's name is inferred from the method's name. It must be unique within the toolbox.
/// - **Tool Description**: The method's documentation comments (`///` or `#[doc = "..."]`) are used as the tool's description.
/// - **Parameter Schema**: A JSON schema is automatically generated from the method's parameters.
///
/// #### 2.2. Requirements and Limitations
///
/// - **Method Receiver**: Exposed tools must be methods that take `&self` as the first argument. Static methods are not supported.
/// - **Return Type**: The return type must be `ToolResult<T>` (`Result<T, ToolError>`) where `T`
///   converts into `ToolOutput`: `ToolResult` (text, `T = String`) or `ToolResult<ToolOutput>`
///   for results with images.
/// - **Serializable Parameters**: All method parameters must be (de)serializable by `serde`.
///
/// ### 3. Advanced Configuration
///
/// The `#[tool(...)]` attribute gives you broad control over the configuration of declared tools.
/// Options are separated by commas, for example `#[tool(name = "lookup", strict)]`. The following
/// options are supported:
/// - `name = "..."`: Overrides the default tool name. This name must be unique within the toolbox.
/// - `strict` (or `strict = true` / `strict = false`): Marks the tool definition as strict, so
///   providers that support it (OpenAI and compatible APIs) force the model's arguments to match
///   the parameter schema exactly. The schema is adapted to the provider's strict rules, for
///   example every parameter becomes required and `additionalProperties` is set to `false`;
///   use `Option<T>` for parameters the model may leave empty (`null`). Not every provider (or
///   every model behind a gateway such as OpenRouter) supports strict tools, so it is opt-in.
///
/// - `parse_json_strings = false`: Turns off the argument repairs for this tool (see below).
///   `#[toolbox(parse_json_strings = false)]` turns them off for every tool of the toolbox;
///   a tool's own option wins.
///
/// ### 4. Tool Arguments
/// The tool's schema is generated based on the method's arguments, which is why they must be serializable.
/// This is primarily syntactic sugar, as all arguments are copied into a new helper structure as serializable fields.
/// This struct derives `serde::Serialize`, `serde::Deserialize`, and `schemars::JsonSchema` to handle argument
/// serialization, deserialization, and schema generation.
///
/// All attributes for the arguments will be moved from the method implementation to the newly generated arguments structure.
/// This allows you to not only provide documentation for the purpose of an argument but also to modify its behavior using
/// `serde` or `schemars` attributes. For more information, refer to the following pages:
/// - [serde](https://serde.rs/field-attrs.html)
/// - [schemars](https://graham.cool/schemars/examples/3-schemars_attrs/)
///
/// Models, local ones especially, often send an argument in the wrong shape: an array or an
/// object as a string with JSON inside, for example `"tags": "[\"a\", \"b\"]"`, or an integer
/// where the schema wants a string, `"item": 804664`. Before deserializing, the generated code
/// repairs what it can: a string that parses as JSON of an allowed type is replaced with the
/// parsed value (`agentai::tool::parse_json_string_arguments`), and an integer whose schema
/// allows a string but no number with its text (`agentai::tool::parse_json_integer_arguments`;
/// only integers, a float has already lost what the model wrote). Every other argument stays
/// as it is, so a wrong one is still an `InvalidArguments` error. Arguments that are not a JSON
/// object at all always get that error with what the model sent, not a serde type mismatch.
/// The repairs are on by default; turn them off with `parse_json_strings = false`.
///
/// # Examples
///
/// ```ignore
/// use agentai::tool::{Tool, ToolBox, ToolError, toolbox};
///
/// struct MyToolBox {
///     my_field: i32,
/// }
///
/// #[toolbox]
/// impl MyToolBox {
///     pub fn new() -> Self {
///         Self { my_field: 69 }
///     }
///
///     /// This tool demonstrates accessing a field on the struct.
///     #[tool]
///     async fn tool_one(&self) -> ToolResult {
///         Ok(format!("Result from tool one: {}", self.my_field))
///     }
///
///     /// This tool takes a parameter with documentation.
///     #[tool]
///     async fn tool_two(&self, #[doc = "The input string."] input: String) -> ToolResult {
///         Ok(format!("Tool two received: {}", input))
///     }
///
///     /// This tool has an altered name.
///     #[tool(name = "my_special_tool")]
///     fn tool_three(
///         &self,
///         /// You can use both methods of providing documentation for an argument
///         value: i32
///     ) -> ToolResult {
///         Ok(format!("Result from tool three with special name and value: {}", value))
///     }
///
///     /// This is a sync tool method example.
///     #[tool]
///     fn tool_sync(&self) -> ToolResult {
///          Ok("This is a synchronous tool result".to_string())
///     }
///
///     // This method will not be exposed as a tool because it lacks the #[tool] attribute.
///     pub fn helper_method(&self) -> i32 {
///         42
///     }
/// }
/// ```
///
/// ## Generated Code
///
/// The `#[toolbox]` macro generates the following:
///
/// 1.  **Parameter Structs**: For each tool with parameters, a private struct is generated
///     (e.g., `ToolTwoParams`). These structs derive `serde::Serialize`, `serde::Deserialize`,
///     and `schemars::JsonSchema` to manage parameter handling and schema generation.
///
/// 2.  **`ToolBox` Implementation**: It generates the `impl ToolBox for YourStruct` block.
///     -   **`tools_definitions`**: This method returns a `Vec<Tool>`, providing the metadata for each exposed tool.
///     -   **`call_tool`**: This method acts as a dispatcher. It matches the tool name of the
///         `ToolCall`, deserializes its JSON `arguments` into the corresponding parameter
///         struct, and invokes the actual method.
///
/// ## Reading the Call
///
/// A parameter of type `&ToolCall` gets the call the model made, for example its `id`, the
/// same id that the `ToolResponse` and the agent events carry. It is not part of the tool's
/// JSON schema.
///
/// ```rust,ignore
/// #[toolbox]
/// impl MyToolBox {
///     /// Starts a job and returns its id.
///     #[tool]
///     async fn start_job(
///         &self,
///         call: &ToolCall,
///         /// What to do
///         task: String,
///     ) -> ToolResult {
///         Ok(format!("job {} started: {task}", call.id))
///     }
/// }
/// ```
#[proc_macro_attribute]
pub fn toolbox(attr: TokenStream, item: TokenStream) -> TokenStream {
    // Parse the #[toolbox] options: parse_json_strings = <bool>
    let mut parse_json_strings = true;
    let parser = syn::punctuated::Punctuated::<Meta, syn::Token![,]>::parse_terminated;
    let options = match syn::parse::Parser::parse(parser, attr) {
        Ok(options) => options,
        Err(err) => return err.to_compile_error().into(),
    };
    for option in options {
        match &option {
            Meta::NameValue(name_value) if name_value.path.is_ident("parse_json_strings") => {
                match bool_value(name_value, "parse_json_strings") {
                    Ok(value) => parse_json_strings = value,
                    Err(err) => return err.to_compile_error().into(),
                }
            }
            _ => {
                return Error::new_spanned(
                    option.to_token_stream(),
                    "Expected `parse_json_strings = <bool>` in toolbox attribute",
                )
                .to_compile_error()
                .into();
            }
        }
    }

    // Parse the original impl block
    let mut item_impl = parse_macro_input!(item as ItemImpl);

    let struct_name = &item_impl.self_ty;
    let struct_ident = match &**struct_name {
        syn::Type::Path(type_path) => type_path
            .path
            .get_ident()
            .expect("Expected an identifier for the struct"),
        _ => {
            return Error::new(
                Span::call_site(),
                "toolbox! macro only supports impl blocks for structs",
            )
            .to_compile_error()
            .into();
        }
    };

    let mut generated_code = TokenStream2::new();
    let mut tool_definitions = TokenStream2::new();
    let mut match_arms = TokenStream2::new();

    // TODO: Maybe we should use BTreeHash to preserve order of tools?
    let mut found_tools = HashSet::new();

    // Pass 1: Collect information for tool definitions and call dispatch
    // We iterate over a reference here because we need the original items again in Pass 2
    for item in item_impl.items.iter_mut() {
        if let ImplItem::Fn(method) = item {
            // Find the #[tool] attribute
            if let Some(tool_attr) = method
                .attrs
                .clone()
                .iter()
                .find(|attr| attr.path().is_ident("tool"))
            {
                // Remove #[tool] attribute
                // #[tool] is used only to mark functions that will be converted into tools
                method.attrs.retain(|attr| !attr.path().is_ident("tool"));

                let fn_name_sig = &method.sig.ident;
                let fn_name = fn_name_sig.to_string();
                let mut tool_name = fn_name.clone();

                // Parse the #[tool] attribute options: name = "...", strict, strict = <bool>
                let mut name_arg_found = false;
                let mut strict: Option<bool> = None;
                let mut tool_parse_json_strings: Option<bool> = None;
                let parser = syn::punctuated::Punctuated::<Meta, syn::Token![,]>::parse_terminated;
                // A bare #[tool] has no arguments; #[tool(...)] must parse, so typos are reported
                if let Meta::List(_) = &tool_attr.meta {
                    let args = match tool_attr.parse_args_with(parser) {
                        Ok(args) => args,
                        Err(err) => return err.to_compile_error().into(),
                    };
                    // Iterate over the parsed options: name = "...", strict, strict = <bool>
                    for arg_meta in args {
                        match arg_meta {
                            Meta::NameValue(name_value) if name_value.path.is_ident("name") => {
                                if name_arg_found {
                                    // Error: Duplicate 'name' argument
                                    return Error::new_spanned(
                                        name_value.to_token_stream(),
                                        "Duplicate 'name' argument in tool attribute",
                                    )
                                    .to_compile_error()
                                    .into();
                                }
                                let Expr::Lit(expr_lit) = &name_value.value else {
                                    // Error: Expected literal value for name
                                    return Error::new_spanned(
                                        name_value.value.to_token_stream(),
                                        "Expected literal value for tool name",
                                    )
                                    .to_compile_error()
                                    .into();
                                };
                                let Lit::Str(lit_str) = &expr_lit.lit else {
                                    // Error: Expected string literal for name
                                    return Error::new_spanned(
                                        expr_lit.to_token_stream(),
                                        "Expected string literal for tool name",
                                    )
                                    .to_compile_error()
                                    .into();
                                };
                                tool_name = lit_str.value();
                                name_arg_found = true;
                            }
                            Meta::Path(path) if path.is_ident("strict") => {
                                if strict.is_some() {
                                    return Error::new_spanned(
                                        path.to_token_stream(),
                                        "Duplicate 'strict' argument in tool attribute",
                                    )
                                    .to_compile_error()
                                    .into();
                                }
                                strict = Some(true);
                            }
                            Meta::NameValue(name_value) if name_value.path.is_ident("strict") => {
                                if strict.is_some() {
                                    return Error::new_spanned(
                                        name_value.to_token_stream(),
                                        "Duplicate 'strict' argument in tool attribute",
                                    )
                                    .to_compile_error()
                                    .into();
                                }
                                let Expr::Lit(syn::ExprLit {
                                    lit: Lit::Bool(lit_bool),
                                    ..
                                }) = &name_value.value
                                else {
                                    return Error::new_spanned(
                                        name_value.value.to_token_stream(),
                                        "Expected `true` or `false` for strict",
                                    )
                                    .to_compile_error()
                                    .into();
                                };
                                strict = Some(lit_bool.value);
                            }
                            Meta::NameValue(name_value)
                                if name_value.path.is_ident("parse_json_strings") =>
                            {
                                if tool_parse_json_strings.is_some() {
                                    return Error::new_spanned(
                                        name_value.to_token_stream(),
                                        "Duplicate 'parse_json_strings' argument in tool attribute",
                                    )
                                    .to_compile_error()
                                    .into();
                                }
                                match bool_value(&name_value, "parse_json_strings") {
                                    Ok(value) => tool_parse_json_strings = Some(value),
                                    Err(err) => return err.to_compile_error().into(),
                                }
                            }
                            _ => {
                                // Error: unknown option
                                return Error::new_spanned(
                                    arg_meta.to_token_stream(),
                                    "Expected `name = \"...\"`, `strict` or `parse_json_strings = <bool>` in tool attribute",
                                )
                                .to_compile_error()
                                .into();
                            }
                        };
                    }
                }

                // Check for duplicate tool names AFTER determining the final tool_name
                if !found_tools.insert(tool_name.clone()) {
                    return Error::new_spanned(
                        tool_attr.to_token_stream(),
                        format!("Duplicate tool name found: {tool_name}"),
                    )
                    .to_compile_error()
                    .into();
                }

                // Extract doc comments for description from #[doc = "..."] attributes (handles /// and /* */) from method
                let description = method
                    .attrs
                    .iter()
                    .filter_map(|attr| match attr.meta.clone() {
                        Meta::NameValue(MetaNameValue {
                            path,
                            value: Expr::Lit(expr_lit),
                            ..
                        }) if path.is_ident("doc") => {
                            match expr_lit.lit {
                                Lit::Str(lit_str) => {
                                    // Remove leading slashes, stars, and whitespace
                                    Some(
                                        lit_str
                                            .value()
                                            .trim()
                                            .trim_start_matches(|c: char| {
                                                c == '/' || c == '*' || c.is_whitespace()
                                            })
                                            .to_string(),
                                    )
                                }
                                _ => None, // Not a string literal
                            }
                        }
                        _ => None, // Not a #[doc = ...] attribute or error
                    })
                    .collect::<Vec<String>>()
                    .join("\n");

                let description_token = if description.trim().is_empty() {
                    quote! { None }
                } else {
                    let desc = description.trim().to_string();
                    quote! { Some(#desc.to_string()) }
                };

                // Generate parameter struct
                let params_struct_name = Ident::new(
                    &format!("{}Params", fn_name.to_upper_camel_case()),
                    fn_name_sig.span(),
                );
                let mut param_fields = TokenStream2::new();
                let mut param_assignments = TokenStream2::new();

                for arg in method.sig.inputs.iter_mut() {
                    // self attribute are type FnArg::Receiver()
                    if let FnArg::Typed(pat_type) = arg {
                        // #[doc = "Documentation"]    // < pat_type.attrs
                        // attribute: Type,            // < pat_type.pat: pat_type.ty
                        // ...
                        let ty = pat_type.ty.clone();

                        // Clone all attributes that will be moved to new structure
                        let attrs = pat_type.attrs.clone();

                        // Clean attributes for tool definition
                        pat_type.attrs.clear();

                        // A `&ToolCall` parameter gets the current call, not a model argument
                        if is_tool_call_ref(&ty) {
                            param_assignments.extend(quote! { call, });
                            continue;
                        }

                        let Pat::Ident(ref pat_ident) = *pat_type.pat else {
                            // Handle other patterns if necessary, or return an error
                            return Error::new_spanned(
                                pat_type.pat.to_token_stream(),
                                "Tool function parameters must be simple identifiers",
                            )
                            .to_compile_error()
                            .into();
                        };

                        let arg_name = &pat_ident.ident;
                        // TODO: Change pub to pub(crate), this structures will be used only inside generated code
                        param_fields.extend(quote! {
                            #(#attrs)* pub #arg_name: #ty,
                        });

                        param_assignments.extend(quote! {
                            params.#arg_name,
                        });
                    }
                }

                if !param_fields.is_empty() {
                    generated_code.extend(quote! {
                       // Parameters struct for #original_fn_name_str
                       #[derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
                       #[allow(dead_code)]
                       #[allow(clippy::all)]
                       struct #params_struct_name {
                           #param_fields
                       }
                    });
                }

                // JSON schema of the parameters struct
                let schema_expr = quote! {
                    {
                        let generator = ::schemars::generate::SchemaSettings::draft2020_12().with(|s| {
                            s.meta_schema = None;
                        }).into_generator();
                        let schema: serde_json::Value =
                            generator.into_root_schema_for::<#params_struct_name>().into();
                        schema
                    }
                };

                // Add to tool definitions
                let schema_token = if param_fields.is_empty() {
                    quote! { None }
                } else {
                    quote! { Some(#schema_expr) }
                };

                let strict_token = match strict {
                    Some(strict) => quote! { tool.strict = Some(#strict); },
                    None => quote! {},
                };

                tool_definitions.extend(quote! {
                    {
                        let mut tool = Tool::new(#tool_name);
                        tool.description = #description_token;
                        tool.schema = #schema_token;
                        #strict_token
                        tool
                    },
                });

                // Add to match arms for call_tool
                let mut method_call = TokenStream2::new();

                if !param_fields.is_empty() {
                    method_call.extend(quote! {
                        #[allow(unused_mut)]
                        let mut arguments = call.arguments.clone();
                    });
                    if tool_parse_json_strings.unwrap_or(parse_json_strings) {
                        // Arrays and objects the model sent as JSON strings, and integers
                        // where the schema wants a string
                        method_call.extend(quote! {
                            static SCHEMA: ::std::sync::OnceLock<serde_json::Value> =
                                ::std::sync::OnceLock::new();
                            let schema = SCHEMA.get_or_init(|| #schema_expr);
                            ::agentai::tool::parse_json_string_arguments(&mut arguments, schema);
                            ::agentai::tool::parse_json_integer_arguments(&mut arguments, schema);
                        });
                    }
                    // Arguments that are not a JSON object cannot deserialize into the
                    // params struct; say what the model sent instead of a serde type error
                    method_call.extend(quote! {
                        if !matches!(arguments, serde_json::Value::Object(_)) {
                            let shown = match &arguments {
                                serde_json::Value::String(text) => text.clone(),
                                other => other.to_string(),
                            };
                            return Err(ToolError::InvalidArguments(format!(
                                "the arguments are not a JSON object: {shown}"
                            )));
                        }
                    });
                    method_call.extend(quote! {
                        let params: #params_struct_name = serde_json::from_value(arguments)
                            .map_err(|e| {
                                ToolError::InvalidArguments(format!(
                                    "invalid arguments for tool '{}': {}", #tool_name, e
                                ))
                            })?;
                    });
                }

                // Errors returned by the method pass through unchanged
                method_call.extend(quote! { self.#fn_name_sig(#param_assignments) });
                if method.sig.asyncness.is_some() {
                    method_call.extend(quote! {.await});
                }
                // A method may return text, a `ToolOutput`, or a `ToolReturn`
                method_call.extend(quote! {.map(::core::convert::Into::into)});

                match_arms.extend(quote! {
                    #tool_name => {
                        #method_call
                    },
                });
            }
        }
    }

    if found_tools.is_empty() {
        return Error::new(Span::call_site(), "No #[tool] definition in impl block")
            .to_compile_error()
            .into();
    }

    // Generate the ToolBox implementation
    let toolbox_impl = quote! {
        #[::async_trait::async_trait]
        impl ToolBox for #struct_ident {

            fn tools_definitions(&self) -> Result<Vec<Tool>, ToolError> {
                Ok(vec![
                    #tool_definitions
                ])
            }

            async fn call_tool(&self, call: &::agentai::ToolCall) -> Result<::agentai::tool::ToolReturn, ToolError> {
                 match call.name.as_str() {
                     #match_arms
                     _ => {
                         Err(ToolError::NotFound(call.name.clone()))
                     }
                 }
            }
        }
    };

    // Combine generated code, the ToolBox impl, and the modified original impl block
    let final_code = quote! {
        #item_impl

        #toolbox_impl

        #generated_code
    };

    final_code.into()
}

/// Whether `ty` is `&ToolCall` (with any path, for example `&agentai::ToolCall`).
fn is_tool_call_ref(ty: &syn::Type) -> bool {
    let syn::Type::Reference(reference) = ty else {
        return false;
    };
    let syn::Type::Path(path) = &*reference.elem else {
        return false;
    };
    path.path
        .segments
        .last()
        .is_some_and(|segment| segment.ident == "ToolCall")
}

/// Reads `name = true` / `name = false`.
fn bool_value(name_value: &MetaNameValue, name: &str) -> Result<bool, Error> {
    match &name_value.value {
        Expr::Lit(syn::ExprLit {
            lit: Lit::Bool(lit_bool),
            ..
        }) => Ok(lit_bool.value),
        other => Err(Error::new_spanned(
            other.to_token_stream(),
            format!("Expected `true` or `false` for {name}"),
        )),
    }
}
